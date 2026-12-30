"""Natural matched questions. Filters depend on metadata only."""

import numpy as np
from base import ensure
from recall import rowdot


def batch(w):
    rng = np.random.default_rng(21302)
    days = 28 * 1440
    start = int(np.datetime64("2021-04-01", "m").astype(int))
    block = (w.end - start) // days
    qrows = []
    refs = []
    for prod in np.unique(w.p[w.m :]):
        for b in np.unique(block[w.m :]):
            q = np.flatnonzero(
                (w.p == prod) & (block == b) & (np.arange(len(w.p)) >= w.m)
            )
            # Pair consecutive random queries in the same block, no condition on prices.
            q = rng.permutation(q)[: (len(q) // 2) * 2].reshape(-1, 2)
            if not len(q):
                continue
            candidates = [
                u
                for u in np.unique(w.p[: w.m])
                if u != prod and (w.p[: w.m] == u).sum() >= 2
            ]
            for pair in q:
                qrows.append(pair)
                # One pair per query pair. Same candidate product, no duplicate.
                p = rng.choice(candidates)
                refs.append(
                    rng.choice(np.flatnonzero(w.p[: w.m] == p), size=2, replace=False)
                )
    q, h = np.asarray(qrows), np.asarray(refs)
    a, b = q.T
    i, j = h.T
    ensure((w.p[a] == w.p[b]).all() and (block[a] == block[b]).all(), "query metadata")
    ensure((w.p[i] == w.p[j]).all() and (w.p[i] != w.p[a]).all(), "candidate metadata")
    ensure((w.end[h].max(1) < w.start[q].min(1)).all(), "causality")
    ensure(len(np.unique(q)) == q.size and (i != j).all(), "reuse")
    return q, h, block[a]


def decide(v):
    return np.where(abs(v) < 1e-12, 0, np.sign(v)).astype(int)


def both(x, q, h):
    return np.column_stack([rowdot(x[k], x[h[:, 0]] - x[h[:, 1]]) for k in q.T])
