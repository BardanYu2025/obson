"""No torch, no fitted weights. Use training quotes only. No holding-out exceptions."""

from pathlib import Path
import hashlib
import json
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def get(length):
    c = json.loads((ROOT / "configs/source.json").read_text())
    base = ROOT.parents[1] / c["base"]
    for name, sha in c["cache"].items():
        with (base / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    data = json.loads((base / "catalog.json").read_text())
    assert data["inputs"] == c["inputs"] and data["design"] == c["design"]
    a = np.memmap(base / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)])
    rows = defaultdict(list)
    for pr, contract, period, split, start, n in data["runs"]:
        if split != "train" or period != 1:
            continue
        assert pr not in ("IF", "OI", "SA", "sn", "lh")
        for i in range(start, start + n - length, length + 1):
            first, last = int(a["m"][i]), int(a["m"][i + length])
            if first // 40320 == last // 40320:
                rows[pr].append((last, first, i))
    keep = []
    for pr in sorted(rows):
        end = -1
        for last, first, i in sorted(rows[pr]):
            if first > end:
                keep.append((i, pr, first // 40320))
                end = last
    return a, keep
