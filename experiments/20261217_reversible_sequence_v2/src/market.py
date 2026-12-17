"""Verify the exact train-only subset of the month-contract cache."""

import hashlib
import json
from pathlib import Path
import numpy as np
from .pool import addresses

ROOT = Path(__file__).resolve().parents[1]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel(cache):
    spec = json.loads((ROOT / "configs/input.json").read_text())
    for key, v in spec["cache"].items():
        if digest(cache / key) != v:
            raise ValueError(key)
    c = json.loads((cache / "catalog.json").read_text())
    if c["inputs"] != spec["inputs_hash"] or c["design"] != spec["design_hash"]:
        raise ValueError("metadata")
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    rows = addresses(c["runs"], bars, 1, "train")
    idx = np.asarray([r[2] for r in rows], dtype="<i8")
    if (
        len(idx) != spec["candidates"]
        or hashlib.sha256(idx.tobytes()).hexdigest() != spec["candidate_sha"]
    ):
        raise ValueError("candidate pool")
    return bars, idx, rows
