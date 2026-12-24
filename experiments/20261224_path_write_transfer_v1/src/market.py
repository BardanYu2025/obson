"""Market arithmetic uses only training tape, no estimation or model imports."""

import sys
from pathlib import Path

import numpy as np

from .identity import ROOT, emit, read, sha, verify


def support(x):
    # Must agree with the writer's address range, bars 2..n.
    hi = x[:, 1:, 1]
    lo = x[:, 1:, 2]
    i, j = hi.argmax(1), lo.argmin(1)
    k = hi.shape[1] - 1 - hi[:, ::-1].argmax(1)
    l = lo.shape[1] - 1 - lo[:, ::-1].argmin(1)
    unique = (i == k) & (j == l)
    all_after = (k < j) | (l < i)
    has_inside = (k + 1 < j) | (l + 1 < i)
    return np.stack(
        [
            np.ones(len(i), bool),
            unique,
            all_after,
            has_inside,
            unique & has_inside,
            (k >= j) & (l >= i),
        ],
        1,
    )


def spread(x):
    assert np.all(x > 0)
    a = x[:, 1:]
    hi = a[:, :, 1] == a[:, :, 1].max(1, keepdims=True)
    lo = a[:, :, 2] == a[:, :, 2].min(1, keepdims=True)
    sums = 1e4 * np.log(a[:, :, 3] / a[:, :, 0]).cumsum(1)
    before = np.pad(sums[:, :-1], ((0, 0), (1, 0)))

    def best(i, j, s, p):
        # max_{i<j} prefix[j-1] - prefix[i] over all exact ties
        small = np.minimum.accumulate(np.where(i, s, np.inf), 1)
        return np.where(j[:, 1:], p[:, 1:] - small[:, :-1], -np.inf).max(1)

    def top(s, p):
        return np.maximum.reduce(
            [
                best(hi, lo, s, p),
                best(lo, hi, -s, -p),
                np.where((hi & lo).any(1), 0.0, -np.inf),
            ]
        )

    return -top(-sums, -before), top(sums, before)


def main(folder):
    rev = verify()
    files = read(ROOT / "configs/tape.json")
    for f, v in files.items():
        assert sha(folder / f) == v["sha256"]
    bars = np.memmap(folder / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    totals = {}
    for p, c, period, split, j, count in read(folder / "runs.json"):
        if split != "train" or period not in (1, 5, 15) or count < 512:
            continue
        a = bars[j : j + (count // 512) * 512, 1:].reshape(-1, 512, 4)
        row = totals.setdefault(str(period), {}).setdefault(p, np.zeros(9, np.int64))
        row[:6] += support(a).sum(0)
        mn, mx = spread(a)
        assert np.isfinite(mn + mx).all() and (mn <= mx + 1.0e-8).all()
        row[6:] += np.array(
            [
                np.sum(mx - mn > 1.0e-8),
                np.sum((mn < -1.0e-8) & (mx > 1.0e-8)),
                np.sum(mx - mn > 1.0),
            ]
        )
    groups = {k: np.stack(list(v.values())).sum(0).tolist() for k, v in totals.items()}
    assert [groups[k][0] for k in ["1", "5", "15"]] == [39681, 6101, 1498]
    emit(
        "support.json",
        dict(
            release=rev,
            columns=[
                "n",
                "unique",
                "certain_order",
                "certain_interior",
                "unique_interior",
                "not_strictly_ordered",
                "body_not_identified",
                "opposite_signs",
                "over_one_bp",
            ],
            total=groups,
            products={
                k: {p: a.tolist() for p, a in v.items()} for k, v in totals.items()
            },
        ),
    )
    print(groups)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
