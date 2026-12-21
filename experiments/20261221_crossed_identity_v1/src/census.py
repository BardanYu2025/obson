"""Pure arithmetic on training prices. No weights. No development addresses."""

import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from .source import ROOT, get


def valid(high, now, close):
    # two backgrounds and two events in each pair. Relative to previous close.
    y = (now[:, None, :, :] > high[:, :, None, :]) & (
        close[:, None, :, :] <= high[:, :, None, :]
    )
    return (y.sum(1) == 1).all(1) & (y.sum(2) == 1).all(1)


def available(p):
    windows = np.lib.stride_tricks.sliding_window_view
    aligned = p.reshape(-1, 2, 512, 4)
    prev = aligned[:, :, 287:-1, 3]
    close = aligned[:, :, 288:, 3] - prev
    h, low = aligned[:, :, :, 1], aligned[:, :, :, 2]
    upper = windows(h, 32, axis=2)[:, :, 256:-1].max(-1) - prev
    lower = prev - windows(low, 32, axis=2)[:, :, 256:-1].min(-1)
    a = valid(upper, h[:, :, 288:] - prev, close)
    b = valid(lower, prev - low[:, :, 288:], -close)
    return np.stack([a.sum(1), b.sum(1), (a | b).sum(1)], 1)


def run(dst):
    dst.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT / "configs/source.json").read_text())["frozen_addresses"]
    f = ROOT.parents[1] / cfg["path"]
    assert hashlib.sha256(f.read_bytes()).hexdigest() == cfg["sha"]
    src = np.load(f)
    a, runs = get()
    idx = src["idx"]
    allowed = np.zeros(len(a), bool)
    for pr, c, period, split, start, size in runs:
        if split == "train" and period == 1 and size >= 520:
            assert pr not in ("IF", "OI", "SA", "sn", "lh")
            allowed[start : start + size - 519] = True
    assert allowed[idx].all()
    rows = []
    for j in range(0, len(idx), 128):
        k = idx[j : j + 128, :, None] + np.arange(512)
        p = np.rint(1e6 * np.log(a["x"][k, :4].reshape(-1, 512, 4))).astype("i8")
        rows.append(available(p))
    nums = np.vstack(rows)
    stats = []
    for v in nums.T:
        sel = v > 0
        n = np.unique(src["blocks"][sel], return_counts=True)[1]
        stats.append(
            dict(
                tests=int(v.sum()),
                parents=int(sel.sum()),
                products=len(np.unique(src["products"][sel])),
                blocks=len(n),
                effective=float(n.sum() ** 2 / (n @ n)) if len(n) else 0.0,
            )
        )
    np.save(dst / "counts.npy", nums)
    (dst / "counts.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print(stats)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
