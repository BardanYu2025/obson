"""Frozen synthetic operator and assignment only, no market inputs."""

import numpy as np
from .identity import CFG


def increment(x, mode):
    assert mode in ("signed", "bounded")
    if mode == "bounded":
        x = x / np.sqrt(1 + (x * x).mean(axis=-1, keepdims=True))
    assert x.ndim == 2 and len(x) >= 1
    k, q = x[:-1], x[-1]
    if not len(k):
        return np.zeros_like(x), np.zeros(1)
    plus, minus = q + k, q - k
    a = np.sqrt(1 + (plus * plus).sum(1))
    b = np.sqrt(1 + (minus * minus).sum(1))
    # Same as (a-b)/2 without subtracting nearly equal norms.
    scores = np.r_[2 * (k @ q) / (a + b), 0.0]
    t = np.tanh(scores - scores.mean())
    r = t - t.mean()
    w = r[:-1]
    left = plus / a[:, None]
    right = minus / b[:, None]
    dq = (w[:, None] * (left - right)).sum(0) * 0.5
    dq /= len(k)
    dk = w[:, None] * (left + right) * 0.5
    return CFG["coefficient"] * np.vstack((dk, dq)), r


def move(x, mode):
    return x + increment(x, mode)[0]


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
