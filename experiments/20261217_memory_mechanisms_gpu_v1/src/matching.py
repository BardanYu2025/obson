"""Deterministic pairs of opposite raw-quote changes in a common contract."""

import numpy as np


def matching(price, contract, block, low=128, high=447):
    # Adjacent changes (a,-a) and (-a,a) of identical size in original quote units.
    d = np.diff(price, axis=1)
    first = d[:, low - 1 : high]
    second = d[:, low : high + 1]
    row, k = np.nonzero((first != 0) & (first == -second))
    a = first[row, k]
    if not len(row):
        return np.empty((0, 3), dtype="i8"), 0
    idx = np.lexsort((row, a > 0, abs(a), k, contract[row], block[row]))
    start = np.r_[
        True,
        (np.diff(block[row[idx]]) != 0)
        | (np.diff(contract[row[idx]]) != 0)
        | (np.diff(k[idx]) != 0)
        | (np.diff(abs(a[idx])) != 0),
    ]
    candidates = []
    edges = np.r_[np.flatnonzero(start), len(row)]
    for j in np.flatnonzero(np.diff(edges) > 1):
        p = idx[edges[j] : edges[j + 1]]
        neg = p[a[p] < 0]
        pos = p[a[p] > 0]
        for left, r in zip(neg, pos):
            candidates.append((int(row[left]), int(row[r]), int(k[left] + low)))
    result = []
    used = set()
    rng = np.random.default_rng(71297)
    for j in rng.permutation(len(candidates)):
        u, v, t = candidates[j]
        if u in used or v in used:
            continue
        used.update((u, v))
        result.append((u, v, t) if rng.integers(2) == 0 else (v, u, t))
    return np.array(result, dtype="i8").reshape(-1, 3), int(len(row))


def verify(price, c, b, pairs):
    ids = pairs[:, :2]
    if np.unique(ids).size != ids.size:
        raise ValueError("duplicate pair")
    if ids.size == 0:
        raise ValueError("no matched turns")
    i, j = ids.T
    if not (np.array_equal(c[i], c[j]) and np.array_equal(b[i], b[j])):
        raise ValueError("contract")
    t = pairs[:, 2, None]
    d = price[ids, t] - price[ids, t - 1]
    if not ((d[:, 1] == -d[:, 0]).all() and (d != 0).all()):
        raise ValueError("sign")
    if not np.array_equal(price[ids, t - 1], price[ids, t + 1]):
        raise ValueError("return")
    return np.sign(d).astype("i1")
