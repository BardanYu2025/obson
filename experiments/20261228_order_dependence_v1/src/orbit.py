"""Frozen address and permutation helpers, no scoring or fitting."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 28 * 1440


def require(ok):
    if not ok:
        raise ValueError("audit invariant")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def addresses(path):
    for file, ref in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        p = path / file
        require(p.stat().st_size == ref["bytes"] and digest(p) == ref["sha256"])
    rows = []
    for product, contract, k, split, start, n in json.loads(
        (path / "runs.json").read_text()
    ):
        if k == 1 and split == "train":
            require(product not in {"lh", "IF", "sn", "OI", "SA"})
            rows.extend(
                (product, contract, t) for t in range(start, start + n - 511, 512)
            )
    require(len(rows) == 39681 and len(set(r[0] for r in rows)) == 39)
    require(all(b[2] >= a[2] + 512 for a, b in zip(rows, rows[1:])))
    return rows


def cuts(x):
    # time, O, H, L, C. i is the first row of the following stretch.
    edges = [0, *list(np.flatnonzero(np.diff(x[:, 0]) != 1) + 1), len(x)]
    j = np.diff(edges).argmax()
    left, right = edges[j], edges[j + 1]
    pivots = np.flatnonzero(x[left : right - 1, 4] == x[left + 1 : right, 1]) + left + 1
    if len(pivots) < 3:
        return None
    prices = x[pivots, 1]
    counts = Counter(prices.tolist())
    p = min(counts, key=lambda v: (-counts[v], v))
    k = (counts[p] - 1) // 2
    if k < 1:
        return None
    a, b, c = map(int, pivots[prices == p][[0, k, 2 * k]])
    if min(b - a, c - b) < 2 or (c - a) * 2 < len(x):
        return None
    return a, b, c


def change(x, abc):
    a, b, c = abc
    swapped = x.copy()
    swapped[a:c, 1:] = np.concatenate([x[b:c, 1:], x[a:b, 1:]])
    return swapped


def seam(x, abc):
    total = 0
    for i in abc:
        _, o, h, low, c = map(int, x[i])
        _, u, v, w, z = map(int, x[i - 1])
        total += abs((c - o) - (z - u)) + abs((h - low) - (v - w))
    return total


def evidence(x):
    abc = cuts(x)
    if abc is None:
        return None
    a, b, c = abc
    swap = change(x, abc)
    if np.array_equal(swap, x):
        return None
    other = (a, a + c - b, c)
    require(cuts(swap) == other and np.array_equal(change(swap, other), x))
    # Reassembled interiors are permutations, and all three changed seams
    # on either side have equal close and next open.
    for y, pts in ((x, abc), (swap, other)):
        require(all(y[j - 1, 4] == y[j, 1] == x[a, 1] for j in pts))

    def mean_diff(v):
        return int(v[a:b].sum()) * (c - b) - int(v[b:c].sum()) * (b - a)

    return np.sign(
        [
            seam(swap, other) - seam(x, abc),
            mean_diff(x[:, 2] - x[:, 3]),
            mean_diff(x[:, 4]),
        ]
    ), c - a
