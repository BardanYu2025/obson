"""Arithmetic only on already exported truth. Never load a model."""

import sys
from pathlib import Path
import numpy as np
from .identity import verify, emit, read, sha, ROOT


def main(root):
    rev = verify()
    hashes = read(ROOT / "configs/examples.json")
    out = {}
    for k in (1, 5, 15):
        copies = []
        for seed in (873, 874):
            rel = f"seed-{seed}/scores/examples-{k}.npz"
            path = root / rel
            assert sha(path) == hashes[rel]
            with np.load(path, allow_pickle=False) as a:
                copies.append((a["truth"], a["tick"]))
        x, t = copies[0]
        assert np.array_equal(x, copies[1][0]) and np.array_equal(t, copies[1][1])
        assert x.shape == (12, 512, 4)
        bp = np.log(x / x[:, :1, :1]) * 1e4
        s = (
            (bp[:, :, 1] - bp[:, :, 2]).sum(1)
            + np.abs(bp[:, 1:, 0] - bp[:, :-1, 3]).sum(1)
        ) / 512
        assert (s > 0).all()
        grid = (1e4 * np.log1p(t[:, None] / x[:, :, 3])) / s[:, None]
        stats = {}
        for side, sign, name in [(1, 1, "high"), (2, -1, "low")]:
            v = sign * x[:, :-1, side]
            addresses = v.argmax(1)
            row = np.arange(12)
            diff = abs(x[row, addresses, 3] - x[row, addresses + 1, 3]) / t
            stats[name] = dict(
                ties=int(((v == v.max(1, keepdims=True)).sum(1) > 1).sum()),
                same_close=int((diff < 0.5).sum()),
                median_abs_ticks=float(np.median(diff)),
            )
        out[str(k)] = dict(
            n=12,
            scale_bp=np.quantile(s, [0, 0.5, 1]).tolist(),
            normalized_tick=np.quantile(grid, [0.05, 0.5, 0.95]).tolist(),
            controls=stats,
        )
    emit("quotes.json", dict(release=rev, fixed_examples=out))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
