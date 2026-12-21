"""Shared post-freeze weak readers. No gradients, no selection on development."""

import numpy as np
from .identity import CFG


def fit(x, y, k):
    # Equal mass for every class, frozen feature standardization and ridge.
    x = np.asarray(x, dtype="f8").reshape(-1, x.shape[-1])
    y = np.asarray(y).ravel()
    ok = y >= 0
    x, y = x[ok], y[ok]
    count = np.bincount(y, minlength=k)
    if len(count) != k or (count == 0).any():
        raise ValueError(("missing calibration class", count))
    w = 1 / (k * count[y])
    mean = w @ x
    sd = np.sqrt(w @ ((x - mean) ** 2)).clip(0.0001)
    z = (x - mean) / sd
    m = z.T * w
    mat = (
        np.linalg.solve(m @ z + CFG["ridge"] * np.eye(z.shape[1]), m @ np.eye(k)[y])
        / sd[:, None]
    )
    return np.vstack((mat, 1.0 / k - mean @ mat))


def apply(x, r):
    return (x.reshape(-1, x.shape[-1]) @ r[:-1] + r[-1]).reshape(*x.shape[:-1], -1)


def tasks(t):
    for j in range(2):
        yield t.y[..., j], 3
    for s in [t.dir, t.order]:
        yield np.where(s == 0, -1, s > 0).astype("i1"), 2


def readers(x, t):
    return [fit(x, y, k) for y, k in tasks(t)]
