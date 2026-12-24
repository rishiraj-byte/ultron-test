"""
sync.py -- the laptop's half of round 12. The PC's half is pc_fetch.py.

    python -m v2b.pc_side.sync            wait for the PC, pull, encode, train as --tag r12
    python -m v2b.pc_side.sync --no-train ...stop before training

Over Tailscale SSH, to the address in pc_address.txt (user@host; not in git). Each thing is pulled and
encoded as soon as the PC has it, so the GPU works while the PC still downloads.
Safe to stop and run again: every step checks what is already done.
"""

from __future__ import annotations

import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np

from v2b import config_v2b as C
from v2b import data
from v2b import train as T

#  user@address of the PC, on one line of a file git ignores: this repository is
#  public and the address is nobody else's business.
_WHERE = pathlib.Path(__file__).with_name("pc_address.txt")
PC = _WHERE.read_text(encoding="utf-8").strip() if _WHERE.exists() else ""
THERE = "brainai_data"
SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30"]
HOURS = 20                       # gives up rather than wait for ever
KEEP_FREE_GB = 5.0               # on C:, which holds Windows' page file
TAG = "r12"


def log(text: str) -> None:
    print("%s  %s" % (time.strftime("%F %T"), text), flush=True)


def pc(command: str, timeout: int = 120) -> str | None:
    """Output of a command on the PC, or None when it cannot be reached."""
    try:
        done = subprocess.run(["ssh", *SSH, PC, "cd %s && %s" % (THERE, command)], timeout=timeout,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None
    if done.returncode:
        if "login.tailscale.com" in done.stderr + done.stdout:
            log("the PC asks for a Tailscale sign-in: " + (done.stderr + done.stdout).strip()[-160:])
        return None
    return done.stdout


def pull(name: str) -> bool:
    """One finished file from the PC, checked by SHA-256, renamed when whole."""
    out = C.ROUND12_DIR / name
    if out.exists():
        return True
    facts = pc("test -f %s && stat -c %%s %s && sha256sum %s" % (name, name, name), 900)
    if not facts:
        return False
    size, sha = facts.split()[:2]
    if shutil.disk_usage(C.ROUND12_DIR).free / 1e9 - int(size) / 1e9 < KEEP_FREE_GB:
        raise SystemExit("%s (%.1f GB) would leave C: under %.0f GB" % (name, int(size) / 1e9, KEEP_FREE_GB))
    part = out.with_name(name + ".part")
    if subprocess.run(["scp", "-q", *SSH, "%s:%s/%s" % (PC, THERE, name), str(part)],
                      stdin=subprocess.DEVNULL).returncode:
        return False
    import hashlib
    digest = hashlib.sha256()
    with open(part, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    if digest.hexdigest() != sha:
        part.unlink()
        log("%s arrived damaged; pulling it again" % name)
        return False
    os.replace(part, out)
    log("pulled %s, %.0f MB, checksum ok" % (name, int(size) / 1e6))
    return True


def choose() -> int:
    """labels.parquet -> picked.json (id + name index) and picks.json (for the PC)."""
    import pyarrow.parquet as pq
    listed = json.loads(T._path("sources.json").read_text())
    counts = collections.Counter()
    for part in ("train", "snd_train", "rare_train"):
        counts.update(np.load(T._path("aud_%s.labels.npy" % part)).tolist())
    picked = data.pick_round12_sounds(pq.read_table(C.ROUND12_DIR / "labels.parquet"), counts,
                                      T._audioset_videos(listed))
    names = data.vocabulary()[0]
    added = collections.Counter(s for _, s in picked)
    log("chose %d clips for %d sound names; most: %s" % (
        len(picked), len(added), ", ".join("%s %d" % (names[s], n) for s, n in added.most_common(6))))
    (C.ROUND12_DIR / "picks.json").write_text(json.dumps([source for source, _ in picked]))
    tmp = C.ROUND12_DIR / "picked.tmp"
    tmp.write_text(json.dumps([[source, int(s)] for source, s in picked]))
    os.replace(tmp, C.ROUND12_DIR / "picked.json")
    return len(picked)


def encoded(kind: str, part: str) -> bool:
    listed = json.loads(T._path("sources.json").read_text())
    stamp = data.round12_stamp(part)
    return bool(stamp) and listed.get("stamp_%s_%s" % (kind, part)) == stamp


def encode(part: str) -> None:
    """In a process of its own, so the lobes leave the card when it ends."""
    log("encoding %s" % part)
    subprocess.run([sys.executable, "-m", "v2b.pc_side.sync", "--encode", part], check=True,
                   cwd=str(C.ROOT))


def encode_here(part: str) -> None:
    from v2b.brain import BrainV2B
    listed = json.loads(T._path("sources.json").read_text())
    T.wait_for_gpu()
    brain = BrainV2B(checkpoint=None, memory_dir=C.CACHE_DIR / "no_memory")
    T.encode_round12(brain, listed, *T._fields(brain.dims), only=(part,))


def main() -> int:
    if "--encode" in sys.argv:
        encode_here(sys.argv[sys.argv.index("--encode") + 1])
        return 0
    if not PC:
        sys.exit("write user@address of the PC in %s first" % _WHERE)
    C.ROUND12_DIR.mkdir(exist_ok=True)
    end, said, asked = time.time() + HOURS * 3600, "", 0.0
    while time.time() < end:
        for part, name in (("inet_more3", "more3.parquet"), ("sketch2_train", "sketch2.parquet")):
            if not encoded("img", part) and pull(name):
                encode(part)
        if not encoded("aud", "r12_train"):
            if not (C.ROUND12_DIR / "picked.json").exists() and pull("labels.parquet"):
                choose()
            if (C.ROUND12_DIR / "picked.json").exists():
                if pull("clips.parquet"):
                    encode("r12_train")
                    #  2 GB on C:, and the PC keeps both the clips and their originals.
                    (C.ROUND12_DIR / "clips.parquet").unlink()
                elif time.time() - asked > 1800:
                    sent = subprocess.run(["scp", "-q", *SSH, str(C.ROUND12_DIR / "picks.json"),
                                           "%s:%s/picks.json" % (PC, THERE)], stdin=subprocess.DEVNULL)
                    if sent.returncode == 0 and pc(
                            #  flock, not pgrep: pgrep -f finds this very command line.
                            "(setsid nohup flock -n clips.lock .venv/bin/python pc_fetch.py clips "
                            "> clips.out 2>&1 < /dev/null &)") is not None:
                        asked = time.time()
                        log("asked the PC to cut the clips")
        if all(encoded(kind, part) for kind, part in T.ROUND12_SPLITS):
            break
        now = pc("tail -n 2 fetch.log; du -sh audioset parts | tr '\\n' ' '; "
                 "echo jobs running: $(pgrep -fc '^.venv/bin/python pc_fetch')")
        if now is None:
            log("the PC did not answer; trying again")
        elif now != said:
            said = now
            log("PC: " + " | ".join(now.strip().splitlines()))
        time.sleep(180)
    else:
        log("time limit: the data is not all here yet")
        return 1
    log("all round-12 data is encoded; C: %.1f GB free, D: %.1f GB free" % (
        shutil.disk_usage(C.ROUND12_DIR).free / 1e9, shutil.disk_usage(C.CACHE_DIR).free / 1e9))
    if "--no-train" in sys.argv:
        return 0
    log("training as --tag %s; the deployed model is not touched" % TAG)
    with open(C.ROOT / "results" / ("%s_run.log" % TAG), "w") as out:
        code = subprocess.run([sys.executable, "-m", "v2b.train", "--tag", TAG], cwd=str(C.ROOT),
                              stdout=out, stderr=subprocess.STDOUT).returncode
    log("training ended with code %d" % code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
