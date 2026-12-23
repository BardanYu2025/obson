"""Algebraic coordinates for a witness only."""

import numpy as np


def orthogonal(rng, m, k):
    return np.linalg.qr(rng.standard_normal((m, k)), mode="reduced")[0]


def witness(seed, n, width):
    # Proof only. Compile a full-size table and a value map for a four-dimensional
    # subspace. No orientation or column in this example goes into a model.
    assert width >= 4 * n
    rng = np.random.default_rng(seed)
    rot = orthogonal(rng, 4, 4)
    addresses = []
    filters = []
    for row, block in zip(rot, np.array_split(np.arange(width), 4)):
        addresses.append(orthogonal(rng, len(block), n))
        filters.append(np.tile(row, (len(block), 1)))
    return np.vstack(addresses).T, np.vstack(filters)


def features(p):
    a = p[0, 0]
    o, h, low, c = p.T
    x = np.column_stack((o / a, c / a, h / np.maximum(o, c), np.minimum(o, c) / low))
    return np.log(x) * 1e4


def quote(q, anchor):
    o, c, u, low = (np.exp(q / 1e4)).T
    return anchor * np.column_stack(
        (
            o,
            np.maximum(o, c) * np.maximum(1.0, u),
            np.minimum(o, c) / np.maximum(1.0, low),
            c,
        )
    )


def history(seed, n):
    rng = np.random.default_rng(seed)
    c = rng.integers(-2, 3, n).cumsum()
    o = np.r_[0, c[:-1]]
    h = np.maximum(o, c) + rng.integers(0, 4, n)
    low = np.minimum(o, c) - rng.integers(0, 4, n)
    return 6000.30 + 0.2 * np.column_stack((o, h, low, c))


def turns(c):
    d = np.diff(c)
    return np.where(d[:-1] * d[1:] < 0, np.sign(d[:-1]), 0)
