"""Verified market data, paired addresses and supervised questions. No torch dependency."""

from pathlib import Path
import hashlib
import os
import shutil
import numpy as np
from .identity import CFG, SOURCE, read, sha
from .pool import addresses

DT = np.dtype([("m", "<i4"), ("x", "<f8", 7)])


def market(work):
    default = Path("/root/autodl-tmp/babel-event-memory-v3/cache")
    old = Path(os.getenv("BABEL_CACHE", default))
    if "BABEL_CACHE" not in os.environ and not old.exists():
        other = Path("/root/autodl-tmp/babel-position-memory-v1/cache")
        if (other / "catalog.json").is_file():
            old = other
    if "BABEL_CACHE" in os.environ and not (old / "catalog.json").is_file():
        raise ValueError("Explicit cache not found")
    if (old / "catalog.json").is_file() or (old / "bars.bin").is_file():
        folder = old
    else:
        folder = work / "cache"
        if not (folder / "catalog.json").exists():
            if shutil.disk_usage(work).free < (CFG["free_disk_gib"] + 4) * 2**30:
                raise OSError("Need 9 GiB total to rebuild cache")
            from .prepare import prepare

            raw = Path(os.getenv("BABEL_DATA", "/root/autodl-tmp/tqdata_2015"))
            prepare(raw, folder)
    return load_market(folder)


def load_market(folder):
    for name, h in SOURCE["cache"].items():
        if sha(folder / name) != h:
            raise ValueError(f"Wrong cache: {folder / name}")
    manifest = read(folder / "catalog.json")
    if (
        manifest["inputs"] != SOURCE["inputs_hash"]
        or manifest["design"] != SOURCE["design_hash"]
        or manifest["bars_sha256"] != SOURCE["cache"]["bars.bin"]
    ):
        raise ValueError("Metadata mismatch")
    print("Verified market cache", folder, flush=True)
    bars = np.memmap(folder / "bars.bin", mode="r", dtype=DT)
    return manifest["runs"], bars


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def panels(runs, bars):
    return {
        (part, p): addresses(runs, bars, p, part)
        for part in ("calibration", "development")
        for p in CFG["periods"]
    }


def raw(bars, idx):
    a = bars["x"][np.asarray(idx, dtype=np.int64)[:, None] + np.arange(513), :4]
    if not np.isfinite(a).all() or a.min() <= 0:
        raise ValueError("Invalid price")
    return a


def offset_array(sequence):
    return np.asarray([row[2] for row in sequence], dtype="<i8")
