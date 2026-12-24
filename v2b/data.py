"""
data.py -- what v2.B learns from and is tested on.

    images  CIFAR-100: 100 classes of 32x32 photos, on disk. Three disjoint
            sets: 250/class to train, 50/class held out from CIFAR's own
            training images to VALIDATE (this fits the memory readout and the
            amygdala, which must not see the test set), and CIFAR's 10,000
            test images to TEST.
    sounds  ESC-50 when present: 2,000 labelled 5-second environmental clips,
            50 classes (CC BY-NC 3.0). Folds 1-3 train, 4 validates, 5 tests.
            Otherwise SYNTHETIC tones -- trivially separable, so a number on
            them only says the auditory path is wired.
"""

from __future__ import annotations

import collections
import csv
import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np

from v2b import config_v2b as C

TONE_NAMES = ("low tone", "high tone", "rising sweep", "falling sweep",
              "hiss of noise", "two-note chord")


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


def cifar_names() -> list[str]:
    with open(C.CIFAR_DIR / "meta", "rb") as handle:
        meta = pickle.load(handle, encoding="latin1")
    return [name.replace("_", " ") for name in meta["fine_label_names"]]


def _cifar_raw(split: str):
    with open(C.CIFAR_DIR / split, "rb") as handle, warnings.catch_warnings():
        #  CIFAR's pickles predate NumPy 2.4 and trip a harmless deprecation.
        warnings.simplefilter("ignore")
        raw = pickle.load(handle, encoding="latin1")
    images = raw["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(images), np.asarray(raw["fine_labels"], np.int64)


def cifar(part: str, per_class: int | None = None, seed: int = C.SEED):
    """part: "train" | "val" | "extra" | "test" -> (uint8 N,32,32,3, labels, ids).

    train, val and extra are disjoint slices of CIFAR's training images
    (extra is stored in memory, never trained on); test is CIFAR's own
    test set. Source ids ("cifar-train:1234") let the dashboard
    show the actual picture behind any memory.
    """
    if part == "test":
        images, labels = _cifar_raw("test")
        keep = np.arange(len(labels))
        if per_class is not None:
            rng = np.random.default_rng(seed)
            keep = np.sort(np.concatenate([
                rng.permutation(np.flatnonzero(labels == c))[:per_class]
                for c in range(100)]))
        return images[keep], labels[keep], ["cifar-test:%d" % i for i in keep]
    images, labels = _cifar_raw("train")
    rng = np.random.default_rng(seed)
    start, take = {"train": (0, C.TRAIN_PER_CLASS),
                   "val": (C.TRAIN_PER_CLASS, C.VAL_PER_CLASS),
                   "extra": (C.TRAIN_PER_CLASS + C.VAL_PER_CLASS, C.EXTRA_PER_CLASS)}[part]
    keep = np.sort(np.concatenate([
        rng.permutation(np.flatnonzero(labels == c))[start:start + take]
        for c in range(100)]))
    return images[keep], labels[keep], ["cifar-train:%d" % i for i in keep]


def cifar_image(source: str) -> np.ndarray | None:
    """The actual 32x32 picture behind a source id, for the memory view."""
    try:
        split, index = source.split(":")
        images, _ = _cifar_cached(split.replace("cifar-", ""))
        return images[int(index)]
    except Exception:                                         # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Tiny-ImageNet: 200 ImageNet classes, 64x64 (Hugging Face: zh-plus/tiny-imagenet)
# ---------------------------------------------------------------------------

_TINY: dict = {}


def _tiny_files():
    from huggingface_hub import snapshot_download
    try:
        root = Path(snapshot_download("zh-plus/tiny-imagenet", repo_type="dataset",
                                      local_files_only=True))
    except Exception:                                         # noqa: BLE001
        return None
    return root


def have_tiny() -> bool:
    return _tiny_files() is not None


def _tiny_classes() -> dict:
    """Tiny-ImageNet label position -> vocabulary index, via WordNet lemmas."""
    import ast
    import json
    root = _tiny_files()
    wnids = next(iter(json.load(open(root / "dataset_infos.json")).values()))[
        "features"]["label"]["names"]
    source = (root / "classes.py").read_text(encoding="utf-8")
    lemmas = ast.literal_eval(source[source.index("{"):source.index("}") + 1])
    vocab = {n.lower(): i for i, n in enumerate(image_vocabulary())}
    out = {}
    for position, wnid in enumerate(wnids):
        if wnid in IMAGENETTE:                  # keep the never-trained test clean
            continue
        for lemma in lemmas[wnid].split(","):
            if lemma.strip().lower() in vocab:
                out[position] = vocab[lemma.strip().lower()]
                break
    return out


def _tiny_table(split: str):
    import pyarrow.parquet as pq
    if split not in _TINY:
        root = _tiny_files()
        path = next((root / "data").glob("%s-*.parquet" % split))
        _TINY[split] = pq.read_table(path)
    return _TINY[split]


def _tiny_decode(cell) -> np.ndarray:
    import io
    from PIL import Image
    data = cell["bytes"] if isinstance(cell, dict) else cell
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), np.uint8)


def tiny_pixels(sources: list[str]) -> np.ndarray:
    """Decode just these pictures (uint8 N,64,64,3). Encoding decodes batch by
    batch: all 90,000 at once needed ~2.2 GB of RAM at the peak, and this
    machine had 2.5 GB free."""
    for split in {s[5:].split(":")[0] for s in sources if s.startswith("tiny-")}:
        _tiny_table(split)          # in bulk, one full read beats 90,000 row-group reads
    return np.stack([picture(s) for s in sources])


_TINY_FILES: dict = {}


def _tiny_row(split: str, index: int):
    """One picture's bytes from the row group that holds it (~15 MB, ~34 ms),
    not the whole split (616 MB, 1.7 s): the dashboard froze for that long
    on its first hover over a Tiny-ImageNet memory."""
    import pyarrow.parquet as pq
    if split not in _TINY_FILES:
        path = next((_tiny_files() / "data").glob("%s-*.parquet" % split))
        handle = pq.ParquetFile(path)
        starts = np.cumsum([0] + [handle.metadata.row_group(g).num_rows
                                  for g in range(handle.num_row_groups)])
        _TINY_FILES[split] = (handle, starts, {})
    handle, starts, last = _TINY_FILES[split]
    group = int(np.searchsorted(starts, index, "right") - 1)
    if group not in last:
        last.clear()                # keep one row group: neighbours are often wanted together
        last[group] = handle.read_row_group(group, columns=["image"]).column("image")
    return last[group][index - int(starts[group])].as_py()


def tiny_imagenet(part: str, seed: int = C.SEED, decode: bool = True):
    """part: "train" | "val" | "test" -> (uint8 N,64,64,3, vocabulary indices, ids).
    With decode=False the first item is None -- use tiny_pixels(ids) per batch.

    train and val are disjoint slices of Tiny-ImageNet's training pictures
    (450 + 50 per class); test is its own 10,000-picture validation set.
    """
    classes = _tiny_classes()
    table = _tiny_table("valid" if part == "test" else "train")
    labels = table.column("label").to_numpy()
    rng = np.random.default_rng(seed)
    keep = []
    for position in classes:
        rows = np.flatnonzero(labels == position)
        if part != "test":
            rows = rng.permutation(rows)
            rows = (rows[:C.TINY_TRAIN_PER_CLASS] if part == "train"
                    else rows[C.TINY_TRAIN_PER_CLASS:C.TINY_TRAIN_PER_CLASS + C.TINY_VAL_PER_CLASS])
        keep.extend(rows.tolist())
    keep = np.sort(np.asarray(keep))
    split = "valid" if part == "test" else "train"
    ids = ["tiny-%s:%d" % (split, i) for i in keep]
    pictures = tiny_pixels(ids) if decode else None
    return pictures, np.asarray([classes[int(labels[i])] for i in keep], np.int64), ids


# ---------------------------------------------------------------------------
# ImageNet photos: the ImageNet classes v2.B had never trained on, as real
# photos (256 px; Hugging Face: benjamin-paine/imagenet-1k-256x256)
# ---------------------------------------------------------------------------

_INET: dict = {}


def have_inet() -> bool:
    return all((C.INET_DIR / ("%s.parquet" % s)).exists() for s in ("train", "test"))


def _inet_excluded() -> set:
    """ImageNet classes never fetched: Tiny-ImageNet's 200 (its test pictures
    come from ImageNet, so training on these classes' photos could leak them)
    and Imagenette's 10 (the never-trained test must stay never-trained)."""
    names = image_vocabulary()
    inet = imagenet_names()
    tiny = set(_tiny_classes().values()) if have_tiny() else set()
    #  Also any class without a name of its own: the merge is case-blind, so
    #  ImageNet's "cardigan" (the sweater) became "Cardigan" (the dog), and
    #  its photos would teach the dog's name for a sweater.
    return ({i for i, n in enumerate(inet) if n not in names or names.index(n) in tiny}
            | set(IMAGENETTE.values()) | set(C.INET_SKIP))


def fetch_imagenet(log=print, more: bool | str = False) -> None:
    """Fetch the first photos of each wanted class, row group by row group.

    The shards are sorted by class (shard 0 holds classes 0-24, ~1,300
    photos each), so a few whole shards would cover a few dozen classes;
    all 40 are 16.5 GB. A row group holds ~100 photos, so reading only each
    class's first row group over HTTP covers every class in ~1.3 GB.
    """
    import os
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")    # the xet backend stalled here
    from huggingface_hub import HfApi, HfFileSystem
    skip = _inet_excluded()
    wanted = {"train": C.INET_TRAIN_PER_CLASS + C.INET_VAL_PER_CLASS,
              "test": C.INET_TEST_PER_CLASS}
    #  more=True: the NEXT photos of each class, after the ones already
    #  fetched (the shards are sorted, so "first N" is deterministic).
    #  more="more2" (round 7): the next ones after those.
    passed = {"more": C.INET_TRAIN_PER_CLASS + C.INET_VAL_PER_CLASS}
    passed["more2"] = passed["more"] + C.INET_MORE_PER_CLASS
    extra = "more2" if more == "more2" else "more"
    if more:
        wanted = {extra: {"more": C.INET_MORE_PER_CLASS, "more2": C.INET_MORE2_PER_CLASS}[extra]}
    files = [s.rfilename for s in HfApi().dataset_info(C.INET_REPO).siblings]
    fs = HfFileSystem()
    C.INET_DIR.mkdir(parents=True, exist_ok=True)
    plan = ((extra, "train"),) if more else (("train", "train"), ("test", "validation"))
    for ours, theirs in plan:
        out = C.INET_DIR / ("%s.parquet" % ours)
        if out.exists():
            continue
        #  RESUMABLE: each shard's photos are saved as soon as it is read. The
        #  first full fetch took ~35 min and was killed at shard 37 of 40 with
        #  nothing written; a restart now skips the shards it already has.
        parts = C.INET_DIR / "parts"
        parts.mkdir(exist_ok=True)
        need = {c: wanted[ours] for c in range(1000) if c not in skip}
        before = {c: passed.get(ours, 0) for c in need}     # photos to pass over first
        shards = sorted(f for f in files if f.startswith("data/%s-" % theirs))
        done = []
        for shard in shards:
            saved = parts / ("%s-%s" % (ours, shard.split("/")[-1]))
            if saved.exists():
                for label in pq.read_table(saved, columns=["label"]).column("label").to_pylist():
                    need[label] = need.get(label, 0) - 1
                #  a resumed shard passed over its share of already-fetched photos too
                for c in list(before):
                    if c in need and need[c] < wanted[ours]:
                        before[c] = 0
                done.append(saved)
                continue
            images, labels = [], []
            with fs.open("datasets/%s/%s" % (C.INET_REPO, shard), "rb",
                         block_size=2 ** 20) as handle:
                parquet = pq.ParquetFile(handle)
                #  By name: "image" is a struct (bytes, path), so the label is
                #  leaf column 2, not field 1.
                column = next(i for i in range(parquet.metadata.num_columns)
                              if parquet.metadata.schema.column(i).path == "label")
                for g in range(parquet.num_row_groups):
                    stats = parquet.metadata.row_group(g).column(column).statistics
                    span = range(int(stats.min), int(stats.max) + 1)
                    if not any(need.get(c, 0) > 0 for c in span):
                        continue
                    rows = parquet.read_row_group(g, columns=["image", "label"])
                    for cell, label in zip(rows.column("image").to_pylist(),
                                           rows.column("label").to_pylist()):
                        if before.get(label, 0) > 0:
                            before[label] -= 1
                            continue
                        if need.get(label, 0) > 0:
                            need[label] -= 1
                            images.append(cell["bytes"])
                            labels.append(label)
            table = pa.table({"image": pa.array(images, pa.binary()),
                              "label": pa.array(labels, pa.int64())})
            pq.write_table(table, saved.with_suffix(".tmp"))
            os.replace(saved.with_suffix(".tmp"), saved)
            done.append(saved)
            log("  %s: %s -- %d photos, %d classes still short"
                % (ours, shard.split("/")[-1], len(labels), sum(1 for v in need.values() if v > 0)))
        table = pa.concat_tables([pq.read_table(f) for f in done])
        #  Small row groups: the dashboard reads one photo at a time. Written
        #  aside and renamed, so an existing file always means a complete one.
        pq.write_table(table, out.with_suffix(".tmp"), row_group_size=256)
        os.replace(out.with_suffix(".tmp"), out)
        #  "more" passed over THIS file's photos, and "more2" over both: a new
        #  one invalidates what comes after it.
        later = {"train": ("more", "more2"), "more": ("more2",)}.get(ours, ())
        for after in later:
            if (C.INET_DIR / ("%s.parquet" % after)).exists():
                (C.INET_DIR / ("%s.parquet" % after)).unlink()
        for f in done:
            f.unlink()
        log("  %s: %d photos of %d classes -> %s"
            % (ours, table.num_rows, len(set(table.column("label").to_pylist())), out))


def _inet_file(split: str) -> Path:
    """Round 12's two files sit on C: (see ROUND12_DIR), the rest in INET_DIR."""
    return (C.ROUND12_DIR if split in ("more3", "sketch2") else C.INET_DIR) / ("%s.parquet" % split)


def _inet_table(split: str):
    import pyarrow.parquet as pq
    if split not in _INET:
        _INET[split] = pq.read_table(_inet_file(split))
    return _INET[split]


def _inet_decode(data: bytes) -> np.ndarray:
    """256x256 RGB. A photo that is not exactly 256 px square is resized,
    so every batch stacks."""
    import io
    from PIL import Image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if image.size != (256, 256):
        image = image.resize((256, 256), Image.BICUBIC)
    return np.asarray(image, np.uint8)


def imagenet_photos(part: str, seed: int = C.SEED):
    """part: "train" | "val" | "test" -> (vocabulary indices, ids).

    train and val split each class's fetched photos (INET_TRAIN_PER_CLASS +
    INET_VAL_PER_CLASS); test is ImageNet's own validation photos.
    """
    names, inet = image_vocabulary(), imagenet_names()
    split = {"test": "test", "more": "more", "more2": "more2"}.get(part, "train")
    labels = _inet_table(split).column("label").to_numpy()
    rng = np.random.default_rng(seed)
    keep = []
    skip = _inet_excluded()
    for c in np.unique(labels):
        if int(c) in skip:
            continue
        rows = np.flatnonzero(labels == c)
        if part in ("train", "val"):
            rows = rng.permutation(rows)
            rows = (rows[:C.INET_TRAIN_PER_CLASS] if part == "train"
                    else rows[C.INET_TRAIN_PER_CLASS:])
        keep.extend(rows.tolist())
    keep = np.sort(np.asarray(keep, np.int64))
    vocab = np.asarray([names.index(inet[int(labels[i])]) for i in keep], np.int64)
    return vocab, ["inet-%s:%d" % (split, i) for i in keep]


def have_inet_more() -> bool:
    return (C.INET_DIR / "more.parquet").exists()


def inet_more_stamp() -> str:
    import hashlib
    path = C.INET_DIR / "more.parquet"
    parts = [str(sorted(_inet_excluded())),
             str((C.INET_MORE_PER_CLASS, C.INET_TRAIN_PER_CLASS, C.INET_VAL_PER_CLASS, C.SEED)),
             str(path.stat().st_size if path.exists() else "missing"),
             str((C.INET_DIR / "train.parquet").stat().st_size
                 if (C.INET_DIR / "train.parquet").exists() else "missing")]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def have_inet_more2() -> bool:
    return (C.INET_DIR / "more2.parquet").exists()


def inet_more2_stamp() -> str:
    import hashlib
    parts = [inet_more_stamp(), str(C.INET_MORE2_PER_CLASS)]
    for split in ("more", "more2"):
        path = C.INET_DIR / ("%s.parquet" % split)
        parts.append(str(path.stat().st_size if path.exists() else "missing"))
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Renditions (round 7): ImageNet classes as art, toys, origami, sketches...
# ---------------------------------------------------------------------------


def imagenet_wnids() -> list[str]:
    """ImageNet's 1,000 WordNet ids in class-index order (sorted). ImageNet-R
    labels by wnid; the list ships in ImageNet-Sketch's classes.py."""
    import json
    import re
    path = C.INET_DIR / "wnids.json"
    if not path.exists():
        from huggingface_hub import hf_hub_download
        source = hf_hub_download(C.SKETCH_REPO, "classes.py", repo_type="dataset",
                                 cache_dir=str(C.VGGSOUND_CACHE))
        wnids = re.findall(r'"(n\d{8})"', Path(source).read_text(encoding="utf-8"))
        assert len(wnids) == 1000 and wnids == sorted(wnids), len(wnids)
        C.INET_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(wnids))
    return json.loads(path.read_text())


def _rendition_excluded() -> set:
    """As _inet_excluded(), but Tiny-ImageNet's classes stay in: its test
    pictures are photos, and these are not."""
    names = image_vocabulary()
    return ({i for i, n in enumerate(imagenet_names()) if n not in names}
            | set(IMAGENETTE.values()) | set(C.INET_SKIP))


def _square256(data: bytes) -> bytes:
    """Shorter side to 256, centre crop, JPEG q90: renditions come at every
    size and shape (sketches up to 400 KB), and _inet_decode would squash a
    non-square one instead of cropping it."""
    import io
    from PIL import Image
    image = Image.open(io.BytesIO(data))
    image.draft("RGB", (256, 256))            # JPEG: decode 20-35 MP inputs at reduced scale
    image = image.convert("RGB")
    w, h = image.size
    k = 256 / min(w, h)
    image = image.resize((max(256, round(w * k)), max(256, round(h * k))), Image.BICUBIC)
    w, h = image.size
    image = image.crop(((w - 256) // 2, (h - 256) // 2, (w - 256) // 2 + 256, (h - 256) // 2 + 256))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue()


def _write_parts(parts: list, out: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.concat_tables([pq.read_table(f) for f in parts])
    pq.write_table(table, out.with_suffix(".tmp"), row_group_size=256)
    os.replace(out.with_suffix(".tmp"), out)
    for f in parts:
        f.unlink()
    return table.num_rows


def _save_part(images: list, labels: list, saved: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.table({"image": pa.array(images, pa.binary()), "label": pa.array(labels, pa.int64())})
    pq.write_table(table, saved.with_suffix(".tmp"))
    os.replace(saved.with_suffix(".tmp"), saved)


def fetch_renditions(log=print, workers: int = 4) -> None:
    """imr.parquet and sketch.parquet in INET_DIR. Resumable: every block of
    10 ImageNet-R row groups (~1,000 pictures) or 25 sketch classes is saved as
    soon as it is read. The first version saved once per 430 MB shard with all
    five in flight; a MemoryError 6 minutes in (the machine was at its commit
    limit) lost everything. A picture that will not decode is skipped."""
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    fs = HfFileSystem()
    index = {w: i for i, w in enumerate(imagenet_wnids())}
    skip = _rendition_excluded()
    parts = C.INET_DIR / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    if not (C.INET_DIR / "imr.parquet").exists():
        shards = sorted(f.rfilename for f in HfApi().dataset_info(C.IMR_REPO).siblings
                        if f.rfilename.endswith(".parquet"))

        def shard(name):
            stem = name.split("/")[-1].rsplit(".", 1)[0]
            done = []
            with fs.open("datasets/%s/%s" % (C.IMR_REPO, name), "rb", block_size=2 ** 22) as handle:
                f = pq.ParquetFile(handle)
                for g0 in range(0, f.num_row_groups, 10):
                    saved = parts / ("imr-%s-g%02d.parquet" % (stem, g0))
                    done.append(saved)
                    if saved.exists():
                        continue
                    images, labels, bad = [], [], 0
                    for g in range(g0, min(g0 + 10, f.num_row_groups)):
                        rows = f.read_row_group(g, columns=["image", "wnid"])
                        for cell, wnid in zip(rows.column("image").to_pylist(),
                                              rows.column("wnid").to_pylist()):
                            if index[wnid] in skip:
                                continue
                            try:
                                images.append(_square256(cell["bytes"]))
                            except Exception:                         # noqa: BLE001
                                bad += 1
                                continue
                            labels.append(index[wnid])
                    _save_part(images, labels, saved)
                    log("  imagenet-r: %s groups %d-%d -- %d pictures%s"
                        % (stem, g0, g0 + 9, len(labels), ", %d unreadable" % bad if bad else ""))
            return done

        with ThreadPoolExecutor(min(2, workers, len(shards))) as pool:
            done = [path for block in pool.map(shard, shards) for path in block]
        log("  imagenet-r: %d pictures -> imr.parquet" % _write_parts(done, C.INET_DIR / "imr.parquet"))

    if not (C.INET_DIR / "sketch.parquet").exists():
        url = "datasets/%s/data/ImageNet-Sketch.zip" % C.SKETCH_REPO
        with fs.open(url, "rb", block_size=2 ** 20) as handle:
            members = [i for i in zipfile.ZipFile(handle).infolist() if not i.is_dir()]
        #  The same file under several classes -- a 1,303-byte placeholder
        #  under 4, one 4,723-byte image under 7, "maillot" vs "maillot tank
        #  suit" -- can be right under one label at most: 102 duplicate groups
        #  (224 files) among the sketches first chosen. Every copy goes.
        copies = collections.Counter((m.CRC, m.file_size) for m in members)
        members = [m for m in members if copies[(m.CRC, m.file_size)] == 1]
        by_class: dict = {}
        for m in sorted(members, key=lambda m: m.header_offset):
            wnid = m.filename.split("/")[-2]
            if wnid in index and index[wnid] not in skip:
                by_class.setdefault(index[wnid], []).append(m.filename)
        #  The first SKETCH_PER_CLASS in zip order: contiguous, so the 8 MB
        #  read-ahead fetches a class in one or two requests.
        classes = sorted(by_class)
        blocks = [classes[k:k + 25] for k in range(0, len(classes), 25)]

        def block(k):
            saved = parts / ("sketch-%03d.parquet" % k)
            want = {c: min(C.SKETCH_PER_CLASS, len(by_class[c])) for c in blocks[k]}
            if saved.exists():
                #  A block saved by the first version could have lost sketches to
                #  a network error (its except covered the read too): only a
                #  block holding every sketch it should is kept.
                have = collections.Counter(pq.read_table(saved, columns=["label"])
                                           .column("label").to_pylist())
                if all(have[c] >= n for c, n in want.items()):
                    return saved
                log("  imagenet-sketch: block %d short -- fetching it again" % (k + 1))
            images, labels, bad = [], [], 0
            with fs.open(url, "rb", block_size=2 ** 23) as handle:
                z = zipfile.ZipFile(handle)
                for c in blocks[k]:
                    for name in by_class[c][:C.SKETCH_PER_CLASS]:
                        try:
                            blob = z.read(name)         # network errors propagate: retried
                        except (zipfile.BadZipFile, NotImplementedError):
                            bad += 1
                            continue
                        try:
                            images.append(_square256(blob))
                        except Exception:                             # noqa: BLE001
                            bad += 1                    # a picture PIL cannot read
                            continue
                        labels.append(c)
            _save_part(images, labels, saved)
            log("  imagenet-sketch: block %d/%d -- %d sketches%s"
                % (k + 1, len(blocks), len(labels), ", %d unreadable" % bad if bad else ""))
            return saved

        with ThreadPoolExecutor(workers) as pool:
            done = list(pool.map(block, range(len(blocks))))
        log("  imagenet-sketch: %d sketches -> sketch.parquet"
            % _write_parts(done, C.INET_DIR / "sketch.parquet"))


def have_renditions() -> bool:
    return all((C.INET_DIR / ("%s.parquet" % s)).exists() for s in ("imr", "sketch"))


def renditions(source: str, part: str, seed: int = C.SEED):
    """source "imr" | "sketch", part "train" | "test" -> (vocabulary indices,
    ids). A hash of each row decides test (REND_TEST_SHARE) or train."""
    names, inet = image_vocabulary(), imagenet_names()
    labels = _inet_table(source).column("label").to_numpy()
    skip = _rendition_excluded()
    keep = [i for i in range(len(labels)) if int(labels[i]) not in skip
            and (_held_out("%s:%d" % (source, i), seed) < C.REND_TEST_SHARE) == (part == "test")]
    vocab = np.asarray([names.index(inet[int(labels[i])]) for i in keep], np.int64)
    return vocab, ["inet-%s:%d" % (source, i) for i in keep]


# ---------------------------------------------------------------------------
# Round 12: what the PC picked (v2b/pc_side/pc_fetch.py)
# ---------------------------------------------------------------------------

ROUND12 = {"inet_more3": "more3", "sketch2_train": "sketch2"}     # split -> its file


def round12_pictures(part: str):
    """part "inet_more3" | "sketch2_train" -> (vocabulary indices, ids)."""
    names, inet = image_vocabulary(), imagenet_names()
    skip = _inet_excluded() if part == "inet_more3" else _rendition_excluded()
    labels = _inet_table(ROUND12[part]).column("label").to_numpy()
    keep = [i for i in range(len(labels)) if int(labels[i]) not in skip]
    vocab = np.asarray([names.index(inet[int(labels[i])]) for i in keep], np.int64)
    return vocab, ["inet-%s:%d" % (ROUND12[part], i) for i in keep]


def pick_round12_sounds(table, counts: dict, used_videos: set, seed: int = C.SEED) -> list[tuple]:
    """[(id, name index)]: the clips of the PC's labels.parquet to train on.

    Rarest names first: a name at 5 clips needs its 6th more than one at 600
    needs its 601st, so if SOUND3_MAX bites it is the common names that wait.
    Never a catch-all, never a video already behind any of our AudioSet clips.
    """
    slot, nodes = _sound_slot(), _ontology()[0]
    broad = {slot[n] for n in C.SOUND_BROAD + ("speech", "music", "silence", "noise") if n in slot}
    by_name: dict = {}
    for name, row, path, labels in zip(*(table.column(c).to_pylist()
                                         for c in ("file", "row", "path", "label"))):
        yt = path.rsplit("/", 1)[-1][1:].rsplit(".", 1)[0]
        if yt in used_videos:
            continue
        s = one_name([nodes[k]["id"] for k in labels])
        if s is not None and s not in broad:
            by_name.setdefault(s, []).append((_held_out(yt, seed), "asetu:%s:%d:%s" % (name, row, yt), yt))
    ranked, taken = [], set()
    for s, clips in by_name.items():
        have = counts.get(s, 0)
        for k, (_, source, yt) in enumerate(sorted(clips)[:max(0, C.SOUND3_UPTO - have)]):
            if yt not in taken:                   # one clip per video
                taken.add(yt)
                ranked.append((have + k, source, s))
    ranked.sort()
    return [(source, s) for _, source, s in ranked[:C.SOUND3_MAX]]


def round12_sounds():
    """-> (vocabulary indices, ids), in clips.parquet's row order."""
    picked = json.loads((C.ROUND12_DIR / "picked.json").read_text())
    return np.asarray([s for _, s in picked], np.int64), [source for source, _ in picked]


def round12_waves(start: int, stop: int) -> list[np.ndarray]:
    """Rows start..stop of clips.parquet as float32 mono at AUDIO_SAMPLE_RATE."""
    import io
    import pyarrow.parquet as pq
    import soundfile
    from v2b.senses import _resample
    if "round12" not in _SND:
        handle = pq.ParquetFile(C.ROUND12_DIR / "clips.parquet")
        starts = np.cumsum([0] + [handle.metadata.row_group(g).num_rows
                                  for g in range(handle.num_row_groups)])
        _SND["round12"] = (handle, starts, {})
    handle, starts, cache = _SND["round12"]
    out = []
    for row in range(start, stop):
        group = int(np.searchsorted(starts, row, "right") - 1)
        if group not in cache:
            cache.clear()
            cache[group] = handle.read_row_group(group, columns=["opus"]).column("opus")
        wave, rate = soundfile.read(io.BytesIO(cache[group][row - int(starts[group])].as_py()),
                                    dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        out.append(_resample(np.asarray(wave[:int(C.SOUND_SECONDS * rate)], np.float32),
                             int(rate), C.AUDIO_SAMPLE_RATE))
    return out


def round12_stamp(part: str) -> str:
    """What a round-12 split was encoded from. "" while its file is not here."""
    import hashlib
    path = (C.ROUND12_DIR / "picked.json" if part == "r12_train" else _inet_file(ROUND12[part]))
    if not path.exists():
        return ""
    rules = str((C.SOUND_RULES, sorted(C.SOUND_SYNONYMS.items()), C.SOUND_SECONDS)
                if part == "r12_train" else (sorted(_inet_excluded()), sorted(_rendition_excluded())))
    return hashlib.sha1(("%s|%s|%d" % (part, rules, path.stat().st_size)).encode()).hexdigest()[:16]


def renditions_stamp() -> str:
    import hashlib
    parts = [str(sorted(_rendition_excluded())), str((C.SKETCH_PER_CLASS, C.REND_TEST_SHARE, C.SEED)),
             "dedup-crc"]
    for split in ("imr", "sketch"):
        path = C.INET_DIR / ("%s.parquet" % split)
        parts.append(str(path.stat().st_size if path.exists() else "missing"))
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def inet_stamp() -> str:
    """What the encoded ImageNet splits were made from: the fetched files, the
    exclusions and the per-class counts. A re-fetch or a rule change must
    re-encode them -- their ids are row numbers in these files."""
    import hashlib
    parts = [str(sorted(_inet_excluded())), str((C.INET_TRAIN_PER_CLASS, C.INET_VAL_PER_CLASS,
                                                 C.INET_TEST_PER_CLASS, C.SEED))]
    for split in ("train", "test"):
        path = C.INET_DIR / ("%s.parquet" % split)
        stat = path.stat() if path.exists() else None
        parts.append("%s:%s" % (split, stat.st_size if stat else "missing"))
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def inet_pixels(sources: list[str]) -> np.ndarray:
    for split in {s[5:].split(":")[0] for s in sources if s.startswith("inet-")}:
        _inet_table(split)          # in bulk, one full read; one at a time, a row group
    return np.stack([picture(s) for s in sources])


_INET_FILES: dict = {}


def _inet_row(split: str, index: int) -> bytes:
    """One photo from its 256-row group, for the dashboard: the whole train
    table is ~0.6 GB, and loading it on a hover froze the UI (as Tiny's did)."""
    import pyarrow.parquet as pq
    if split not in _INET_FILES:
        handle = pq.ParquetFile(_inet_file(split))
        starts = np.cumsum([0] + [handle.metadata.row_group(g).num_rows
                                  for g in range(handle.num_row_groups)])
        _INET_FILES[split] = (handle, starts)
    handle, starts = _INET_FILES[split]
    group = int(np.searchsorted(starts, index, "right") - 1)
    column = handle.read_row_group(group, columns=["image"]).column("image")
    return column[index - int(starts[group])].as_py()


def picture(source: str) -> np.ndarray | None:
    """The actual picture behind any stored source id (CIFAR or Tiny-ImageNet)."""
    if source.startswith("cifar"):
        return cifar_image(source)
    if source.startswith("tiny-"):
        try:
            split, index = source[5:].split(":")
            cell = (_TINY[split].column("image")[int(index)].as_py() if split in _TINY
                    else _tiny_row(split, int(index)))
            return _tiny_decode(cell)
        except Exception:                                     # noqa: BLE001
            return None
    if source.startswith("inet-"):
        try:
            split, index = source[5:].split(":")
            cell = (_INET[split].column("image")[int(index)].as_py() if split in _INET
                    else _inet_row(split, int(index)))
            return _inet_decode(cell)
        except Exception:                                     # noqa: BLE001
            return None
    return None


_CIFAR_CACHE: dict = {}


def _cifar_cached(split: str):
    if split not in _CIFAR_CACHE:
        _CIFAR_CACHE[split] = _cifar_raw(split)
    return _CIFAR_CACHE[split]


# ---------------------------------------------------------------------------
# Sounds
# ---------------------------------------------------------------------------


def have_esc50() -> bool:
    return (C.ESC50_DIR / "meta" / "esc50.csv").exists()


def audio_names() -> list[str]:
    if not have_esc50():
        return list(TONE_NAMES)
    rows = _esc50_rows()
    names = {}
    for row in rows:
        names[int(row["target"])] = row["category"].replace("_", " ")
    return [names[i] for i in range(len(names))]


def _esc50_rows() -> list[dict]:
    with open(C.ESC50_DIR / "meta" / "esc50.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def audio(part: str) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """part: "train" | "val" | "test" -> (waves at 16 kHz, labels, source ids)."""
    if not have_esc50():
        count = dict(zip(("train", "val", "test"), C.AUDIO_TONES))[part]
        seed = {"train": C.SEED, "val": C.SEED + 1, "test": C.SEED + 2}[part]
        waves, labels = tones(count, seed)
        return waves, labels, ["tone:%s:%d" % (part, i) for i in range(count)]
    from v2b.senses import read_audio
    folds = dict(zip(("train", "val", "test"), C.ESC50_FOLDS))[part]
    waves, labels, sources = [], [], []
    for row in _esc50_rows():
        if int(row["fold"]) in folds:
            path = C.ESC50_DIR / "audio" / row["filename"]
            waves.append(read_audio(path))
            labels.append(int(row["target"]))
            sources.append("esc50:%s" % row["filename"])
    return waves, np.asarray(labels, np.int64), sources


# ---------------------------------------------------------------------------
# More sounds: AudioSet's balanced set, labelled by v2.B's own sound names
# ---------------------------------------------------------------------------

_SND: dict = {}


def _hf_local(repo: str, pattern: str) -> list[Path]:
    from huggingface_hub import snapshot_download
    try:
        root = Path(snapshot_download(repo, repo_type="dataset", local_files_only=True))
    except Exception:                                         # noqa: BLE001
        return []
    return sorted(root.glob(pattern))


def have_more_sounds() -> bool:
    return bool(_hf_local(C.AUDIOSET_REPO, "data/*.parquet")
                and _hf_local(C.ONTOLOGY_REPO, "**/ontology.json")
                and _hf_local(C.FSD50K_REPO, "ground_truth/dev.csv"))


def _esc50_held_sources() -> set:
    """Freesound recordings behind ESC-50's validation and test folds. 229
    FSD50K clips are cut from these same recordings; training on them would
    be training on the test."""
    held = {f for part in ("val", "test") for f in dict(zip(("train", "val", "test"),
                                                           C.ESC50_FOLDS))[part]}
    return {row["src_file"] for row in _esc50_rows() if int(row["fold"]) in held}


def _fsd_rows():
    """Every usable FSD50K row: (split "train"/"val"/"eval", file, row, fname, [ids])."""
    import csv
    import pyarrow.parquet as pq
    if "fsd" not in _SND:
        root = _hf_local(C.FSD50K_REPO, "ground_truth/dev.csv")[0].parent.parent
        truth = {}
        for name, split_of in (("dev", None), ("eval", "eval")):
            with open(root / "ground_truth" / ("%s.csv" % name), newline="") as handle:
                for row in csv.DictReader(handle):
                    truth[(name, row["fname"])] = (split_of or row["split"], row["mids"].split(","))
        leaked = _esc50_held_sources()
        #  FSD50K's val/test must not hold the recordings ESC-50's TRAINING
        #  clips were cut from either: the model trained on those clips.
        every = {row["src_file"] for row in _esc50_rows()}
        rows = []
        for path in sorted((root / "data").glob("*.parquet")):
            names = pq.read_table(path, columns=["name"]).column("name").to_pylist()
            for r, name in enumerate(names):
                folder, file = name.split("/")
                fname = file.rsplit("_", 1)[0]
                key = ("dev" if folder.startswith("dev") else "eval", fname)
                if key in truth:
                    split, mids = truth[key]
                    if fname in (leaked if split == "train" else every):
                        continue
                    rows.append((split, path.name, r, fname, mids))
        _SND["fsd"] = rows
    return _SND["fsd"]


def _ontology():
    """AudioSet's ontology: node list (the label indices point into it),
    id -> node, and id -> every ancestor id."""
    import json
    if "onto" not in _SND:
        nodes = json.loads(_hf_local(C.ONTOLOGY_REPO, "**/ontology.json")[0].read_text())
        by_id = {n["id"]: n for n in nodes}
        parents: dict = {}
        for n in nodes:
            for child in n["child_ids"]:
                parents.setdefault(child, set()).add(n["id"])
        ancestors = {}
        for node_id in by_id:
            seen, todo = set(), list(parents.get(node_id, ()))
            while todo:
                p = todo.pop()
                if p not in seen:
                    seen.add(p)
                    todo.extend(parents.get(p, ()))
            ancestors[node_id] = seen
        _SND["onto"] = (nodes, by_id, parents, ancestors)
    return _SND["onto"]


CONDITIONS = "/t/dd00123"          # AudioSet: "Channel, environment and background"


def _sound_slot() -> dict:
    """Our sound name (lowercase) -> its vocabulary index. Cached: building
    the vocabulary reads AST's config, and one_name() asks per clip."""
    if "slot" not in _SND:
        offset = sound_offset()
        _SND["slot"] = {n.lower(): offset + i for i, n in enumerate(sound_vocabulary())}
    return _SND["slot"]


def _our_name(node: dict) -> str:
    """AudioSet's display name, cut as audioset_names() cuts it -- and, for
    the same sound under another word, ESC-50's name (SOUND_SYNONYMS)."""
    name = node["name"].split(",")[0].strip().lower()
    return C.SOUND_SYNONYMS.get(name, name)


def one_name(node_ids) -> int | None:
    """A clip's AudioSet labels -> ONE vocabulary index, or None.

    Clips carry several labels (a dog barking outside: Dog, Bark, Outside).
    Scene tags go ("Inside, small room" would become "inside" and merge
    different rooms); a label implied by a more specific one goes; Speech,
    Music, Noise and Silence give way to anything specific; what is left must
    agree on one name, or share an ancestor at most two levels up that is a
    vocabulary name. Anything else is dropped rather than guessed.
    """
    nodes, by_id, parents, ancestors = _ontology()
    slot = _sound_slot()
    esc = sound_offset() + len(audio_names())
    ids = sorted(i for i in set(node_ids) if i in by_id
                 and not by_id[i]["name"].startswith(("Inside,", "Outside,")))
    #  Recording conditions (echo, field recording, radio...) are how a sound
    #  was captured, not what it is: they give way to any other label.
    condition = [i for i in ids if CONDITIONS in ancestors[i]]
    if len(condition) < len(ids):
        ids = [i for i in ids if i not in condition]
    #  An ESC-50 name beats its own subtypes ({Sheep, Bleat} is "sheep",
    #  {Siren, Police car} is "siren"): the test asks for the ESC-50 name.
    esc_ids = [i for i in ids if slot.get(_our_name(by_id[i]), esc) < esc]
    ids = [i for i in ids if not any(e in ancestors[i] for e in esc_ids)]
    ids = [i for i in ids if not any(i in ancestors[j] for j in ids if j != i)]
    named = [i for i in ids if _our_name(by_id[i]) in slot]
    specific = [i for i in named if _our_name(by_id[i]) not in ("speech", "music", "noise",
                                                                  "silence")]
    named = specific or named
    names = {_our_name(by_id[i]) for i in named}
    if len(names) == 1:
        return slot[names.pop()]
    if len(names) > 1:
        def near(i):
            out, frontier = {}, {i}
            for depth in (1, 2):
                frontier = set().union(*(parents.get(f, set()) for f in frontier))
                for f in frontier:
                    out.setdefault(f, depth)
            return out
        reach = [near(i) for i in named]
        common = set(reach[0]).intersection(*reach[1:])
        common = sorted(c for c in common if _our_name(by_id[c]) in slot)
        if common:
            #  Ties broken by id: set order changed labels between processes.
            best = min(common, key=lambda c: (max(r[c] for r in reach), c))
            return slot[_our_name(by_id[best])]
    return None


def _audioset_rows():
    """Every AudioSet row: (split "train"/"eval", file, row, youtube id, [node ids])."""
    import pyarrow.parquet as pq
    if "aset" not in _SND:
        nodes = _ontology()[0]
        rows = []
        for path in _hf_local(C.AUDIOSET_REPO, "data/*.parquet"):
            split = "train" if path.name.startswith("train") else "eval"
            table = pq.read_table(path, columns=["path", "label"])
            for r, (p, labels) in enumerate(zip(table.column("path").to_pylist(),
                                                table.column("label").to_pylist())):
                yt = p.rsplit("/", 1)[-1][1:].rsplit(".", 1)[0]
                rows.append((split, path.name, r, yt, [nodes[k]["id"] for k in labels]))
        _SND["aset"] = rows
    return _SND["aset"]


def _held_out(key: str, seed: int) -> float:
    """A stable 0..1 number per clip: which held-out clips are val, which test."""
    import hashlib
    return int(hashlib.sha1(("%d:%s" % (seed, key)).encode()).hexdigest()[:8], 16) / 2 ** 32


def more_sounds(part: str, seed: int = C.SEED):
    """part: "train" | "val" | "atest" | "ftest" -> (vocabulary indices, ids).

    train: AudioSet's balanced training segments + FSD50K's dev-train clips,
    in one hash-shuffled order, at most SOUND_CAP per name (SOUND_BROAD_CAP
    for catch-alls) so both sources share each name. val: SOUND_VAL from
    AudioSet's evaluation segments + SOUND_VAL from FSD50K's dev-val. atest /
    ftest: SOUND_TEST from the rest of AudioSet's evaluation segments / from
    FSD50K's eval set -- two separate tests.
    """
    labels, ids = [], []
    count: dict = {}
    broad = {_sound_slot()[n] for n in C.SOUND_BROAD if n in _sound_slot()}
    aset = [("aset",) + r for r in _audioset_rows()]
    fsd = [("fsd",) + r for r in _fsd_rows()]
    held = sorted((r for r in aset if r[1] == "eval"), key=lambda r: _held_out(r[4], seed))
    cut = int(len(held) * 0.3)
    if part == "train":
        pool = [r for r in aset if r[1] == "train"] + [r for r in fsd if r[1] == "train"]
        groups = [sorted(pool, key=lambda r: _held_out(r[4], seed))]
    elif part == "val":
        groups = [held[:cut], sorted((r for r in fsd if r[1] == "val"),
                                     key=lambda r: _held_out(r[4], seed))]
    elif part == "atest":
        groups = [held[cut:]]
    else:
        groups = [sorted((r for r in fsd if r[1] == "eval"), key=lambda r: _held_out(r[4], seed))]
    limit = {"val": C.SOUND_VAL, "atest": C.SOUND_TEST, "ftest": C.SOUND_TEST}.get(part)
    for group in groups:
        taken = 0
        for source, split, name, r, key, node_ids in group:
            slot = one_name(node_ids)
            if slot is None:
                continue
            if part == "train":
                cap = C.SOUND_BROAD_CAP if slot in broad else C.SOUND_CAP
                if count.get(slot, 0) >= cap:
                    continue
                count[slot] = count.get(slot, 0) + 1
            labels.append(slot)
            ids.append("%s:%s:%d:%s" % (source, name, r, key))
            taken += 1
            if limit and taken >= limit:
                break
    return np.asarray(labels, np.int64), ids


def have_extra_sounds() -> bool:
    files = [p.name for p in _hf_local(C.AUDIOSET_EXTRA_REPO, "data/*.parquet")]
    return bool(files) and all(f.split("/")[-1] in files for f in C.AUDIOSET_EXTRA_FILES)


def extra_sounds(seed: int = C.SEED):
    """Rare names only: clips from AudioSet's unbalanced set whose one name has
    fewer than SOUND_EXTRA_UPTO training clips so far, up to that many. No
    catch-alls, no clip whose YouTube id is in the balanced or eval lists."""
    import pyarrow.parquet as pq
    slot = _sound_slot()
    nodes = _ontology()[0]
    taken = collections.Counter(more_sounds("train")[0].tolist())
    broad = {slot[n] for n in C.SOUND_BROAD + ("speech", "music", "silence", "noise")
             if n in slot}
    seen_yt = {r[3] for r in _audioset_rows()}
    rows = []
    for path in _hf_local(C.AUDIOSET_EXTRA_REPO, "data/*.parquet"):
        if not any(path.name == f.split("/")[-1] for f in C.AUDIOSET_EXTRA_FILES):
            continue
        table = pq.read_table(path, columns=["path", "label"])
        for r, (p, labels) in enumerate(zip(table.column("path").to_pylist(),
                                            table.column("label").to_pylist())):
            yt = p.rsplit("/", 1)[-1][1:].rsplit(".", 1)[0]
            if yt not in seen_yt:
                rows.append((path.name, r, yt, [nodes[k]["id"] for k in labels]))
    labels, ids = [], []
    for name, r, yt, node_ids in sorted(rows, key=lambda x: _held_out(x[2], seed)):
        s = one_name(node_ids)
        if s is None or s in broad or taken[s] >= C.SOUND_EXTRA_UPTO:
            continue
        taken[s] += 1
        labels.append(s)
        ids.append("asetu:%s:%d:%s" % (name, r, yt))
    return np.asarray(labels, np.int64), ids


def extra_sounds_stamp() -> str:
    import hashlib
    files = [p for p in _hf_local(C.AUDIOSET_EXTRA_REPO, "data/*.parquet")
             if any(p.name == f.split("/")[-1] for f in C.AUDIOSET_EXTRA_FILES)]
    parts = [more_sounds_stamp(), str(C.SOUND_EXTRA_UPTO), str(C.SOUND_BROAD)]
    parts += ["%s:%d" % (f.name, f.stat().st_size) for f in files]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def more_sounds_stamp() -> str:
    """What the encoded sound splits were made from (files, rules, counts)."""
    import hashlib
    files = (_hf_local(C.AUDIOSET_REPO, "data/*.parquet")
             + sorted((_hf_local(C.FSD50K_REPO, "ground_truth/dev.csv")[0].parent.parent
                       / "data").glob("*.parquet")))
    parts = [C.SOUND_RULES, str(C.ESC50_FOLDS), str(sorted(C.SOUND_SYNONYMS.items())),
             str((C.SOUND_CAP, C.SOUND_BROAD_CAP, C.SOUND_BROAD, C.SOUND_VAL, C.SOUND_TEST,
                  C.SOUND_SECONDS, C.SEED))]
    parts += ["%s:%d" % (f.name, f.stat().st_size) for f in files]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def _unused_more_sounds_v1(part: str, seed: int = C.SEED):
    """(the AudioSet-only first version, kept out of use)"""
    labels, ids = [], []
    count: dict = {}
    broad = set()
    order, limit = [], None
    for split, name, r, yt, node_ids in order:
        slot = one_name(node_ids)
        if slot is None:
            continue
        if part == "train":
            cap = C.SOUND_BROAD_CAP if slot in broad else C.SOUND_CAP
            if count.get(slot, 0) >= cap:
                continue
            count[slot] = count.get(slot, 0) + 1
        labels.append(slot)
        ids.append("aset:%s:%d:%s" % (name, r, yt))
        if limit and len(ids) >= limit:
            break
    return np.asarray(labels, np.int64), ids


# ---------------------------------------------------------------------------
# VGGSound (round 7): a third recording source -- YouTube -- for names v2.B
# already has. Only the audio is fetched, never the 26 GB of video beside it.
# ---------------------------------------------------------------------------


def _vgg_root() -> Path | None:
    snaps = sorted(C.VGGSOUND_CACHE.glob("datasets--%s/snapshots/*"
                                         % C.VGGSOUND_REPO.replace("/", "--")))
    return snaps[-1] if snaps else None


def _vgg_rows() -> list[tuple[str, str]]:
    """(clip id, VGGSound label) for every row of the metadata, in file order.
    file_name is video/<clip>/video.mp4; the audio is audio/<clip>/audio.wav."""
    if "vgg" not in _SND:
        with open(_vgg_root() / "metadata.csv", newline="", encoding="utf-8") as handle:
            _SND["vgg"] = [(row["file_name"].split("/")[1], row["text"])
                           for row in csv.DictReader(handle)]
    return _SND["vgg"]


def _vgg_marker() -> Path:
    return C.VGGSOUND_CACHE / "v2b_vggsound_fetched.json"


def fetch_vggsound(log=print, workers: int = 8) -> None:
    """The wav of every clip VGGSOUND_NAMES keeps (~3.8 GB at 16 kHz), into
    VGGSOUND_CACHE. Resumable: files already there are skipped. A marker lists
    what the repo did not have, so have_vggsound() can tell done from partial."""
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    def get(name):
        return hf_hub_download(C.VGGSOUND_REPO, name, repo_type="dataset",
                               cache_dir=str(C.VGGSOUND_CACHE))

    get("metadata.csv")
    _SND.pop("vgg", None)
    root = _vgg_root()
    todo = [clip for clip, label in _vgg_rows() if label in C.VGGSOUND_NAMES
            and not (root / "audio" / clip / "audio.wav").exists()]
    missing = []

    def one(clip):
        try:
            get("audio/%s/audio.wav" % clip)
        except Exception as error:                            # noqa: BLE001
            if "404" not in str(error) and "EntryNotFound" not in type(error).__name__:
                raise
            missing.append(clip)

    log("  vggsound: %d clips to fetch" % len(todo))
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(one, todo)):
            if i % 500 == 0:
                log("  vggsound: %d/%d" % (i, len(todo)))
    _vgg_marker().write_text(json.dumps({"missing": sorted(missing)}))
    log("  vggsound: done, %d not in the repo" % len(missing))


def have_vggsound() -> bool:
    return bool(C.VGGSOUND_NAMES) and _vgg_root() is not None and _vgg_marker().exists()


def vggsound(exclude_youtube: set, seed: int = C.SEED):
    """-> (vocabulary indices, ids "vgg:<clip>"): every kept clip that is here
    and whose YouTube video is in none of our AudioSet splits (an AudioSet test
    clip and a VGGSound training clip can be cut from one video), in a stable
    hash-shuffled order."""
    slot = _sound_slot()
    root = _vgg_root()
    rows = [(clip, label) for clip, label in _vgg_rows() if label in C.VGGSOUND_NAMES
            and clip.rsplit("_", 1)[0] not in exclude_youtube
            and (root / "audio" / clip / "audio.wav").exists()]
    rows.sort(key=lambda r: _held_out(r[0], seed))
    labels = np.asarray([slot[C.VGGSOUND_NAMES[label]] for _, label in rows], np.int64)
    return labels, ["vgg:%s" % clip for clip, _ in rows]


def vggsound_stamp(exclude_youtube: set) -> str:
    import hashlib
    parts = [str(sorted(C.VGGSOUND_NAMES.items())), str(len(exclude_youtube)),
             hashlib.sha1("|".join(sorted(exclude_youtube)).encode()).hexdigest(),
             str((C.SOUND_SECONDS, C.SEED)),
             _vgg_marker().read_text() if _vgg_marker().exists() else "unfetched"]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def more_waves(sources: list[str]) -> list[np.ndarray]:
    """Decode these clips to float32 mono at AUDIO_SAMPLE_RATE."""
    import io
    import pyarrow.parquet as pq
    import soundfile
    from v2b.senses import _resample
    files = {("aset", p.name): p for p in _hf_local(C.AUDIOSET_REPO, "data/*.parquet")}
    fsd_root = _hf_local(C.FSD50K_REPO, "ground_truth/dev.csv")
    if fsd_root:
        files.update({("fsd", p.name): p
                      for p in (fsd_root[0].parent.parent / "data").glob("*.parquet")})
    files.update({("asetu", p.name): p for p in _hf_local(C.AUDIOSET_EXTRA_REPO, "data/*.parquet")})
    column = {"aset": "opus", "fsd": "audio", "asetu": "opus"}
    out = []
    for source in sources:
        if source.startswith("vgg:"):
            wave, rate = soundfile.read(_vgg_root() / "audio" / source[4:] / "audio.wav",
                                        dtype="float32")
            if wave.ndim > 1:
                wave = wave.mean(axis=1)
            wave = np.asarray(wave[:int(C.SOUND_SECONDS * rate)], np.float32)
            out.append(_resample(wave, int(rate), C.AUDIO_SAMPLE_RATE))
            continue
        kind, name, row = source.split(":")[:3]
        key = (kind, name)
        if key not in _SND:
            handle = pq.ParquetFile(files[key])
            starts = np.cumsum([0] + [handle.metadata.row_group(g).num_rows
                                      for g in range(handle.num_row_groups)])
            _SND[key] = (handle, starts, {})
        handle, starts, cache = _SND[key]
        group = int(np.searchsorted(starts, int(row), "right") - 1)
        if group not in cache:
            cache.clear()
            cache[group] = handle.read_row_group(group, columns=[column[kind]]).column(column[kind])
        cell = cache[group][int(row) - int(starts[group])].as_py()
        data = cell["bytes"] if isinstance(cell, dict) else cell
        wave, rate = soundfile.read(io.BytesIO(data), dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        wave = np.asarray(wave[:int(C.SOUND_SECONDS * rate)], np.float32)
        out.append(_resample(wave, int(rate), C.AUDIO_SAMPLE_RATE))
    return out


def tones(count: int, seed: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Synthetic sounds, 0.6-1.6 s, jittered pitch and loudness."""
    rng = np.random.default_rng(seed)
    rate = C.AUDIO_SAMPLE_RATE
    waves, labels = [], []
    for index in range(count):
        kind = index % len(TONE_NAMES)
        t = np.arange(int(rate * rng.uniform(0.6, 1.6)), dtype=np.float32) / rate
        jitter = float(rng.uniform(0.85, 1.15))
        if kind == 0:
            wave = np.sin(2 * np.pi * 220 * jitter * t)
        elif kind == 1:
            wave = np.sin(2 * np.pi * 1760 * jitter * t)
        elif kind == 2:
            wave = np.sin(2 * np.pi * np.cumsum(np.linspace(200, 2000 * jitter, t.size)) / rate)
        elif kind == 3:
            wave = np.sin(2 * np.pi * np.cumsum(np.linspace(2000 * jitter, 200, t.size)) / rate)
        elif kind == 4:
            wave = rng.normal(0, 0.5, t.size)
        else:
            wave = 0.5 * (np.sin(2 * np.pi * 440 * jitter * t) + np.sin(2 * np.pi * 660 * jitter * t))
        waves.append((float(rng.uniform(0.15, 0.6)) * wave).astype(np.float32))
        labels.append(kind)
    return waves, np.asarray(labels, np.int64)


# ---------------------------------------------------------------------------
# The vocabulary: every name frontal can answer with
# ---------------------------------------------------------------------------


def imagenet_names() -> list[str]:
    """The 1,000 ImageNet class names, as torchvision ships them."""
    from torchvision.models import ResNet50_Weights
    return list(ResNet50_Weights.IMAGENET1K_V1.meta["categories"])


def audioset_names() -> list[str]:
    """AudioSet's 527 sound classes -- read from AST's config, already on disk.
    Only the first phrase of each is kept: "Male speech, man speaking" ->
    "male speech"."""
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593",
                                            local_files_only=True)
    except Exception:                                         # noqa: BLE001
        return []
    return [config.id2label[i].split(",")[0].strip().lower()
            for i in range(len(config.id2label))]


def _merge(first: list[str], more: list[str]) -> list[str]:
    seen = {n.lower() for n in first}
    out = list(first)
    for name in more:
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


def image_vocabulary() -> list[str]:
    names = cifar_names()                   # first, so CIFAR label i is index i
    if "imagenet" in C.IMAGE_VOCABULARY:
        names = _merge(names, imagenet_names())
    return names


def sound_vocabulary() -> list[str]:
    names = audio_names()                   # first, so ESC-50 target t is offset + t
    if "audioset" in C.SOUND_VOCABULARY:
        names = _merge(names, audioset_names())
    return names


def vocabulary() -> tuple[list[str], list[str]]:
    """The names frontal starts with: things to see, then sounds to hear."""
    images, sounds = image_vocabulary(), sound_vocabulary()
    return images + sounds, ["image"] * len(images) + ["sound"] * len(sounds)


def sound_offset() -> int:
    """Where the sound names begin in the vocabulary."""
    return len(image_vocabulary())


# ---------------------------------------------------------------------------
# The open-vocabulary test: pictures of things v2.B never trained on
# ---------------------------------------------------------------------------

#  Imagenette's ten classes, by WordNet id -> ImageNet class index. None of the
#  ten is a CIFAR-100 class, so v2.B has never been trained on any of them.
IMAGENETTE = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491,
              "n03028079": 497, "n03394916": 566, "n03417042": 569, "n03425413": 571,
              "n03445777": 574, "n03888257": 701}


OPEN_PER_CLASS = 200          # pictures per never-trained class in the test


def _imagenette_parquet():
    """Imagenette (320 px) as one parquet file from the Hugging Face hub --
    fast.ai's own bucket delivered 12 KB/s here, the hub ~1.5 MB/s."""
    from huggingface_hub import hf_hub_download
    try:
        parquet = hf_hub_download("johnowhitaker/imagenette2-320",
                                  "data/train-00000-of-00001.parquet",
                                  repo_type="dataset", local_files_only=True)
        info = hf_hub_download("johnowhitaker/imagenette2-320", "dataset_infos.json",
                               repo_type="dataset", local_files_only=True)
        return parquet, info
    except Exception:                                         # noqa: BLE001
        return None, None


def have_imagenette() -> bool:
    return _imagenette_parquet()[0] is not None


def imagenette(per_class: int = OPEN_PER_CLASS, seed: int = C.SEED):
    """Pictures of ten things v2.B never trained on -> (PIL images, vocabulary
    indices, source ids). None of the ten is a CIFAR-100 class."""
    import io
    import json
    import pyarrow.parquet as pq
    from PIL import Image

    parquet, info = _imagenette_parquet()
    features = next(iter(json.load(open(info)).values()))["features"]
    label_names = features["label"]["names"]
    names = image_vocabulary()
    imagenet = imagenet_names()
    wanted = {}
    for position, label in enumerate(label_names):
        #  Labels are WordNet ids (n01440764) or readable names; map either.
        if label in IMAGENETTE:
            wanted[position] = names.index(imagenet[IMAGENETTE[label]])
        elif label in names:
            wanted[position] = names.index(label)
    table = pq.read_table(parquet).to_pandas()
    rng = np.random.default_rng(seed)
    images, labels, sources = [], [], []
    for position, slot in sorted(wanted.items()):
        rows = np.flatnonzero(table["label"].to_numpy() == position)
        for row in np.sort(rng.permutation(rows)[:per_class]):
            cell = table.iloc[int(row)]["image"]
            data = cell["bytes"] if isinstance(cell, dict) else cell
            images.append(Image.open(io.BytesIO(data)).convert("RGB"))
            labels.append(slot)
            sources.append("imagenette:%d" % int(row))
    return images, np.asarray(labels, np.int64), sources
