"""Post hoc upper bounds from exported prices only. No model or market loader."""

import numpy as np
from pathlib import Path
import sys
from .identity import CFG, sha, verify, read, ROOT, emit


def upper(q, p):
    # Clamp perfect high and low to the legal half-lines set by predicted endpoints.
    a = p.copy()
    a[:, :, 1] = np.maximum(q[:, :, 1], np.maximum(p[:, :, 0], p[:, :, 3]))
    a[:, :, 2] = np.minimum(q[:, :, 2], np.minimum(p[:, :, 0], p[:, :, 3]))
    return a


def audit(folder):
    rev = verify()
    hashes = read(ROOT / "configs/examples.json")
    result = {"release_commit": rev}
    for seed in CFG["seeds"]:
        result[str(seed)] = {}
        for period in (1, 5, 15):
            rel = f"seed-{seed}/scores/examples-{period}.npz"
            f = folder / rel
            assert sha(f) == hashes[rel]
            with np.load(f, allow_pickle=False) as a:
                q, p, t = a["truth"], a["price"], a["tick"]
            assert (
                q.shape == p.shape == (12, 512, 4) and np.all(q > 0) and np.all(p > 0)
            )
            y = upper(q, p)
            rec = {}
            for unit in ("bp", "tick"):

                def hit(z):
                    e = (
                        np.abs(1e4 * np.log(z / q))
                        if unit == "bp"
                        else np.abs(z - q) / t[:, None, None]
                    )
                    return e < 0.5

                original = hit(p)
                best = hit(y).all(2)
                assert np.array_equal(best, original[:, :, [0, 3]].all(2))
                assert not (original.all(2) & ~best).any()
                rec[unit] = dict(
                    total=int(best.size),
                    original=int(original.all(2).sum()),
                    best=int(best.sum()),
                    open=int(original[:, :, 0].sum()),
                    close=int(original[:, :, 3].sum()),
                )
            result[str(seed)][str(period)] = rec
    emit("bounds.json", result)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
