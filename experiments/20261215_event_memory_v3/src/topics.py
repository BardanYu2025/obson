"""Sampling and evaluation addresses. No model-dependent filtering."""

import numpy as np

from .common import DESIGN as D

SCALES = (16, 64, 256, 512)


def disjoint(m, split, per):
    if split not in ("train", "development"):
        raise ValueError("No holdout access")
    candidates = []
    for i in m.pools[split, per]:
        for j in range(0, m.runs[i][5] - 511, 512):
            time = m.get((i, j), 512)["time"]
            candidates.append((int(time[0]), int(time[-1]), m.runs[i][0], (i, j)))
    end = {}
    rows = []
    for s, t, key, addr in sorted(candidates):
        if s > end.get(key, -1):
            end[key] = t
            rows.append(addr)
    return rows


class Sampler:
    """Three groups of distinct products, no dependence on arm, seed or microbatch."""

    def __init__(self, market):
        self.m = market
        self.groups = {}
        for p in D["periods"]:
            ids = market.tables["train", p, 513][0]
            groups = {}
            for i in ids:
                symbol, _, period, split, _, n = market.runs[i]
                if period != p or split != "train" or n < 513:
                    raise ValueError("Bad training segment")
                groups.setdefault(symbol, []).append((int(i), n - 512))
            self.groups[p] = [
                (np.asarray(rows)[:, 0], np.cumsum(np.asarray(rows)[:, 1]))
                for _, rows in sorted(groups.items())
            ]
            if len(groups) < 6:
                raise ValueError("Need six products per training period")

    def draw(self, step):
        rng = np.random.default_rng([D["split_seed"], step])
        rows = []
        sizes = []
        for i, p in enumerate(D["periods"]):
            k = 5 + int((i + step) % 3 == 0)
            sizes.append(k)
            groups = self.groups[p]
            for j in rng.choice(len(groups), k, replace=False):
                ids, ends = groups[j]
                off = rng.integers(ends[-1])
                r = ends.searchsorted(off, side="right")
                rows.append((int(ids[r]), int(off - (ends[r - 1] if r else 0))))
        return rows, sizes
