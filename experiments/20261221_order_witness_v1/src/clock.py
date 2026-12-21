"""Arithmetic from already saved margins only. No model imports."""

import numpy as np
import hashlib
import json
import sys
from pathlib import Path
from .blocks import bootstrap


def compare(raw, valid, blocks):
    _, _, t, p, _, _, _, c = np.sign(raw.T)
    q = 0.5 + 0.5 * t * p
    r = 0.5 + 0.5 * t * c
    arr = np.column_stack([q, r, q - r])
    assert np.isfinite(arr[valid]).all()
    a = bootstrap(arr[valid], blocks[valid], lambda v: v)
    arr[~valid] = [0, 1, -1]
    return dict(
        order=["residual_visible", "clock_on_residual", "difference"],
        measured=a,
        adverse=bootstrap(arr, blocks, lambda v: v),
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "configs/origin.json").read_text())["clock"]
    f = root.parents[1] / spec["path"]
    assert hashlib.sha256(f.read_bytes()).hexdigest() == spec["sha256"]
    x = np.load(f, allow_pickle=False)
    report = compare(x["raw"], x["valid"], x["blocks"])
    with Path(sys.argv[1]).open("x") as dst:
        json.dump(report, dst, indent=2, allow_nan=False)
        dst.write("\n")
    print(report)
