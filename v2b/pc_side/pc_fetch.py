#!/usr/bin/env python3
"""
pc_fetch.py -- round 12's data side. Runs on the second PC, not the laptop.

    python pc_fetch.py sounds      AudioSet files -> audioset/, then labels.parquet
    python pc_fetch.py photos      the next ImageNet photos of each class -> more3.parquet
    python pc_fetch.py sketches    the next ImageNet sketches of each class -> sketch2.parquet
    python pc_fetch.py clips       picks.json (from the laptop) -> clips.parquet

WHY TWO MACHINES. The PC has 214 GB free and no GPU; the laptop has the GPU and
9 GB free on D:. So the PC downloads, keeps every original, and picks out what
training needs; the laptop receives only that. It imports nothing from v2b: plan.json, written on the laptop, carries
the rules (which classes to leave out, how many pictures are already used).

Every stage is resumable: a finished file or block is never fetched twice.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")     # the xet backend stalled on this line before
HOME = Path(__file__).resolve().parent
PLAN = json.loads((HOME / "plan.json").read_text())
FLOOR_GB = 30                                        # leave the PC's other projects room


def log(stage: str, text: str) -> None:
    line = "%s [%s] %s" % (time.strftime("%F %T"), stage, text)
    print(line, flush=True)
    with open(HOME / "fetch.log", "a") as handle:
        handle.write(line + "\n")


def room() -> None:
    free = shutil.disk_usage(HOME).free / 1e9
    if free < FLOOR_GB:
        raise SystemExit("only %.0f GB free on the PC; stopping at the %d GB floor" % (free, FLOOR_GB))


def retry(stage: str, what: str, job, tries: int = 8):
    """The line drops for minutes at a time; a night's job must outlive that."""
    for attempt in range(tries):
        try:
            return job()
        except (SystemExit, KeyboardInterrupt):
            raise
        except Exception as error:                                # noqa: BLE001
            wait = min(300, 10 * 2 ** attempt)
            log(stage, "%s failed (%s: %s); again in %d s" % (what, type(error).__name__,
                                                             str(error)[:120], wait))
            time.sleep(wait)
    raise SystemExit("%s: gave up on %s after %d tries" % (stage, what, tries))


def save(columns: dict, path: Path, rows: int = 256) -> None:
    """Written aside and renamed: an existing file is always a complete one."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table(columns), path.with_suffix(".tmp"), row_group_size=rows)
    os.replace(path.with_suffix(".tmp"), path)


def join(parts: list, out: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.concat_tables([pq.read_table(p) for p in parts])
    pq.write_table(table, out.with_suffix(".tmp"), row_group_size=256)   # read a picture at a time
    os.replace(out.with_suffix(".tmp"), out)
    return table.num_rows


# ---------------------------------------------------------------------------
# AudioSet
# ---------------------------------------------------------------------------

def sounds() -> None:
    import pyarrow.parquet as pq
    repo, files = PLAN["audioset_repo"], PLAN["audioset_files"]
    folder = HOME / "audioset"
    folder.mkdir(exist_ok=True)
    url = "https://huggingface.co/api/datasets/%s/tree/main/data?limit=1000" % repo
    listed = retry("sounds", "file list", lambda: json.load(urllib.request.urlopen(url, timeout=60)))
    facts = {x["path"].split("/")[-1]: (x["size"], x["lfs"]["oid"]) for x in listed if "lfs" in x}

    def one(name: str) -> None:
        size, sha = facts[name]
        out, part = folder / name, folder / (name + ".part")
        if out.exists():
            return
        room()

        def pull():
            if not (part.exists() and part.stat().st_size == size):
                subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "5", "--speed-limit", "2000",
                                "--speed-time", "120", "-o", str(part),
                                "https://huggingface.co/datasets/%s/resolve/main/data/%s" % (repo, name)],
                               check=True)
            digest = hashlib.sha256()
            with open(part, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 22), b""):
                    digest.update(block)
            if digest.hexdigest() != sha:
                part.unlink()
                raise IOError("checksum differs")
            os.replace(part, out)
        started = time.time()
        retry("sounds", name, pull)
        log("sounds", "%s  %.0f MB  checksum ok  %.0f min" % (name, size / 1e6,
                                                             (time.time() - started) / 60))

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, files))
    #  Only the labels go to the laptop: which clips to keep is decided there,
    #  by the same one_name() rules that labelled every clip so far.
    out = {"file": [], "row": [], "path": [], "label": []}
    for name in files:
        table = pq.read_table(folder / name, columns=["path", "label"])
        out["file"] += [name] * table.num_rows
        out["row"] += list(range(table.num_rows))
        out["path"] += table.column("path").to_pylist()
        out["label"] += table.column("label").to_pylist()
    save(out, HOME / "labels.parquet", rows=65536)
    log("sounds", "DONE %d clips in %d files -> labels.parquet" % (len(out["row"]), len(files)))


def clips() -> None:
    """The clips the laptop chose, in its order, as one file."""
    import pyarrow.parquet as pq
    picks = json.loads((HOME / "picks.json").read_text())          # ["asetu:<file>:<row>:<youtube id>"]
    want = collections.defaultdict(dict)
    for i, source in enumerate(picks):
        _, name, row, _ = source.split(":", 3)
        want[name][int(row)] = i
    found: dict = {}
    for name, rows in want.items():
        handle, start = pq.ParquetFile(HOME / "audioset" / name), 0
        for g in range(handle.num_row_groups):
            n = handle.metadata.row_group(g).num_rows
            hit = [r for r in range(start, start + n) if r in rows]
            if hit:
                column = handle.read_row_group(g, columns=["opus"]).column("opus")
                for r in hit:
                    cell = column[r - start].as_py()
                    found[rows[r]] = cell["bytes"] if isinstance(cell, dict) else cell
            start += n
    if len(found) != len(picks):
        raise SystemExit("clips: %d of %d found" % (len(found), len(picks)))
    save({"opus": [found[i] for i in range(len(picks))], "source": picks}, HOME / "clips.parquet", rows=64)
    log("clips", "DONE %d clips -> clips.parquet (%.2f GB)"
        % (len(picks), (HOME / "clips.parquet").stat().st_size / 1e9))


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------

def photos() -> None:
    """Photos PASS+1 .. PASS+TAKE of every wanted class. The shards are sorted
    by class, so the footers say where each class sits, and only the row groups
    that hold those photos are read: ~1.5 GB of the 16.5."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    out = HOME / "more3.parquet"
    if out.exists():
        return log("photos", "DONE already")
    repo, first, take = PLAN["inet_repo"], PLAN["photo_pass"], PLAN["photo_take"]
    skip = set(PLAN["photo_skip"])
    fs, parts = HfFileSystem(), HOME / "parts"
    parts.mkdir(exist_ok=True)
    shards = sorted(f.rfilename for f in retry("photos", "file list",
                                               lambda: HfApi().dataset_info(repo).siblings)
                    if f.rfilename.startswith("data/train-"))

    def labels_of(shard):
        """[(row group, its labels)], read from the footer where a group holds one class."""
        def job():
            groups = []
            #  cache "none": a label chunk is a few hundred bytes, and any
            #  read-ahead would fetch a megabyte of photos with each one.
            with fs.open("datasets/%s/%s" % (repo, shard), "rb", cache_type="none") as handle:
                f = pq.ParquetFile(handle)
                column = next(i for i in range(f.metadata.num_columns)
                              if f.metadata.schema.column(i).path == "label")
                for g in range(f.num_row_groups):
                    meta = f.metadata.row_group(g)
                    stats = meta.column(column).statistics
                    groups.append([int(stats.min)] * meta.num_rows if stats.min == stats.max
                                  else f.read_row_group(g, columns=["label"]).column("label").to_pylist())
            return groups
        return retry("photos", "labels of " + shard, job)

    with ThreadPoolExecutor(6) as pool:
        maps = list(pool.map(labels_of, shards))
    seen: collections.Counter = collections.Counter()
    plan = []
    for shard, groups in zip(shards, maps):
        wanted = {}
        for g, labels in enumerate(groups):
            rows = []
            for r, label in enumerate(labels):
                if label not in skip and first <= seen[label] < first + take:
                    rows.append(r)
                seen[label] += 1
            if rows:
                wanted[g] = rows
        plan.append((shard, wanted))
    log("photos", "%d photos wanted, in %d row groups"
        % (sum(len(r) for _, w in plan for r in w.values()), sum(len(w) for _, w in plan)))

    def fetch(item):
        shard, wanted = item
        saved = parts / ("more3-" + shard.split("/")[-1])
        if saved.exists() or not wanted:
            return saved if saved.exists() else None

        def job():
            room()
            images, labels = [], []
            with fs.open("datasets/%s/%s" % (repo, shard), "rb", cache_type="none") as handle:
                f = pq.ParquetFile(handle)
                for g, rows in wanted.items():
                    table = f.read_row_group(g, columns=["image", "label"]).take(rows)
                    images += [c["bytes"] for c in table.column("image").to_pylist()]
                    labels += table.column("label").to_pylist()
            save({"image": images, "label": labels}, saved)
            log("photos", "%s  %d photos" % (shard.split("/")[-1], len(labels)))
        retry("photos", shard, job)
        return saved

    with ThreadPoolExecutor(3) as pool:
        done = [p for p in pool.map(fetch, plan) if p]
    log("photos", "DONE %d photos -> more3.parquet" % join(done, out))


def square256(blob: bytes) -> bytes:
    """data._square256, copied: shorter side to 256, centre crop, JPEG q90."""
    import io
    from PIL import Image
    image = Image.open(io.BytesIO(blob))
    image.draft("RGB", (256, 256))
    image = image.convert("RGB")
    w, h = image.size
    k = 256 / min(w, h)
    image = image.resize((max(256, round(w * k)), max(256, round(h * k))), Image.BICUBIC)
    w, h = image.size
    image = image.crop(((w - 256) // 2, (h - 256) // 2, (w - 256) // 2 + 256, (h - 256) // 2 + 256))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue()


def sketches() -> None:
    """Sketches PASS+1 .. PASS+TAKE of every wanted class, in zip order, by the
    rules that chose the first PASS (data.fetch_renditions): a file that sits
    under several classes is dropped everywhere."""
    import zipfile
    from huggingface_hub import HfFileSystem
    out = HOME / "sketch2.parquet"
    if out.exists():
        return log("sketches", "DONE already")
    fs, parts = HfFileSystem(), HOME / "parts"
    parts.mkdir(exist_ok=True)
    url = "datasets/%s/data/ImageNet-Sketch.zip" % PLAN["sketch_repo"]
    first, take = PLAN["sketch_pass"], PLAN["sketch_take"]
    index, skip = {w: i for i, w in enumerate(PLAN["wnids"])}, set(PLAN["sketch_skip"])

    def listing():
        with fs.open(url, "rb", block_size=2 ** 20) as handle:
            return [i for i in zipfile.ZipFile(handle).infolist() if not i.is_dir()]
    members = retry("sketches", "zip listing", listing)
    copies = collections.Counter((m.CRC, m.file_size) for m in members)
    by_class: dict = {}
    for m in sorted((m for m in members if copies[(m.CRC, m.file_size)] == 1),
                    key=lambda m: m.header_offset):
        wnid = m.filename.split("/")[-2]
        if wnid in index and index[wnid] not in skip:
            by_class.setdefault(index[wnid], []).append(m)
    chosen = {c: ms[first:first + take] for c, ms in by_class.items() if len(ms) > first}
    classes = sorted(chosen)
    blocks = [classes[k:k + 25] for k in range(0, len(classes), 25)]
    log("sketches", "%d sketches of %d classes wanted, %.1f GB"
        % (sum(map(len, chosen.values())), len(classes),
           sum(m.compress_size for ms in chosen.values() for m in ms) / 1e9))

    def block(k):
        saved = parts / ("sketch2-%03d.parquet" % k)
        if saved.exists():
            return saved

        def job():
            room()
            images, labels, bad = [], [], 0
            with fs.open(url, "rb", block_size=2 ** 22) as handle:
                z = zipfile.ZipFile(handle)
                for c in blocks[k]:
                    for m in chosen[c]:
                        try:
                            blob = z.read(m.filename)       # a network error propagates: retried
                        except (zipfile.BadZipFile, NotImplementedError):
                            bad += 1
                            continue
                        try:
                            images.append(square256(blob))
                        except Exception:                             # noqa: BLE001
                            bad += 1                        # a picture PIL cannot read
                            continue
                        labels.append(c)
            save({"image": images, "label": labels}, saved)
            log("sketches", "block %d/%d  %d sketches, %d unreadable"
                % (k + 1, len(blocks), len(labels), bad))
        retry("sketches", "block %d" % (k + 1), job)
        return saved

    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(block, range(len(blocks))))
    log("sketches", "DONE %d sketches -> sketch2.parquet" % join(done, out))


if __name__ == "__main__":
    {"sounds": sounds, "photos": photos, "sketches": sketches, "clips": clips}[sys.argv[1]]()
