"""Bound variable-length records at every assessed offset, without executing a model."""

import numpy as np


def zig(x):
    return np.where(x >= 0, 2 * x, -2 * x - 1)


def cost(x, k):
    q = x >> k
    return np.where(q >= 15, 39, q + 1 + k)


def bounds(data):
    # Every start is re-anchored. Bound both possible parity bits, including negative historical gaps.
    r, g, u, d = np.moveaxis(data.astype("i8"), -1, 0)
    v = np.stack((zig(r), 4 * abs(g) + 2, u + 256, d + 256), -1)
    if v.min() < 0 or v.max() >= 2**24:
        raise ValueError("transport range")
    best = np.full((*r.shape[:-1], 224, 4), 10**7, dtype="i8")
    for k in range(6, 16):
        w = cost(v, k)
        c = np.cumsum(w, axis=-2)
        y = c[..., 511:, :] - c[..., :224, :] + w[..., :224, :]
        y[..., 0] += cost(zig(r[..., :224] - g[..., :224]), k) - w[..., :224, 0]
        # Reset first gap can still store 1. Bound all interior gaps as if writable.
        y[..., 1] += (
            cost(zig(g[..., 511:]), k)
            - w[..., 511:, 1]
            + cost(np.int64(2), k)
            - w[..., :224, 1]
        )
        best = np.minimum(best, y)
    return 4 + (best.sum(-1) + 7) // 8


def all_sizes(p):
    x = np.concatenate([bounds(p.q[j : j + 32]) for j in range(0, len(p), 32)])
    return dict(
        count=x.size,
        mean=float(x.mean()),
        maximum=int(x.max()),
        above=int((x > 3072).sum()),
    )
