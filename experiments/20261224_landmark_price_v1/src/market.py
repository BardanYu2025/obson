"""No networks. Independent NumPy calculation of upper bounds for hard access."""

import sys
from pathlib import Path

import numpy as np

from .identity import ROOT, emit, read, sha, verify


def bounds(q):
    L = q.shape[1] - 1
    t = np.arange(L + 1)[None, :, None]
    f = t / L
    d = q - (q[:, 0:1] * (1 - f) + q[:, -1:] * f)
    s = (d * d).sum((1, 2))
    v = d[:, 1:-1]
    k = t[:, 1:-1]
    a = np.cumsum(t * d, 1)[:, 1:-1] / k
    b = np.cumsum(((L - t) * d)[:, ::-1], 1)[:, ::-1][:, 1:-1] / (L - k)
    cost = L / 3 + (1 / k + 1 / (L - k)) / 6
    gain = ((2 * (a + b - v) - cost * v) * v).sum(2)
    i = np.arange(len(q))
    fidx = (v * v).sum(2).argmax(1)
    opt = gain.argmax(1)
    mid = L // 2 - 1
    best = gain[i, opt]
    far = gain[i, fidx]
    active = s > 1e-14
    assert (s - best >= -1e-6).all()
    den = np.where(active, s, 1)
    return np.column_stack(
        [
            active,
            (best / den) * active,
            (far / den) * active,
            (gain[:, mid] / den) * active,
            (best < -1e-8) & active,
            (far < -1e-8) & active,
            (np.abs(fidx - opt) > L / 8) & active,
            (best - far > 0.1 * s) & active,
        ]
    )


def main(source):
    rev = verify()
    for f, v in read(ROOT / "configs/tape.json").items():
        assert sha(source / f) == v["sha256"]
    records = read(source / "runs.json")
    bars = np.memmap(source / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    by = {}
    for p, c, k, split, j, count in records:
        if split != "train" or k not in (1, 5, 15) or count < 512:
            continue
        a = bars[j : j + count // 512 * 512, 1:].reshape(-1, 512, 4)
        assert (a > 0).all()
        y = 1e4 * np.log(a / a[:, :1, :1])
        v = bounds(y)
        total = by.setdefault(str(k), {}).setdefault(p, np.zeros(9))
        total += np.r_[len(a), v.sum(0)]
    overall = {k: np.stack(list(p.values())).sum(0).tolist() for k, p in by.items()}
    assert [overall[k][0] for k in ["1", "5", "15"]] == [39681, 6101, 1498]
    emit(
        "market.json",
        dict(
            release=rev,
            cols=[
                "n",
                "nonlinear",
                "sum_best",
                "sum_farthest",
                "sum_middle",
                "best_worse_than_line",
                "farthest_worse_than_line",
                "moved_over_eighth",
                "gain_difference_over_tenth",
            ],
            total=overall,
            by_product={
                k: {p: v.tolist() for p, v in group.items()} for k, group in by.items()
            },
        ),
    )
    print(overall)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
