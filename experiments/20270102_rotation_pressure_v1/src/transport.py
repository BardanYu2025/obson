"""A rotating two-component value plus price and gap totals. No fitted network."""

import numpy as np


def unit(t):
    return np.cos(t) + 1j * np.sin(t)


def vector(z):
    return z[..., 2].astype(float) + 1j * z[..., 3].astype(float)


def pack(d, g, b):
    return np.stack([d, g, b.real, b.imag], axis=-1)


def encode(x, q, dtype=np.float32):
    a, b, k = q
    d, g, r, w = np.moveaxis(x, -1, 0)
    t = np.arange(1, x.shape[-2] + 1)
    c = d.cumsum(-1)
    v = unit(a * t + b * c) * (r + 1j * (w + k * d))
    return pack(c, g.cumsum(-1), v.cumsum(-1)).astype(dtype)


def span(z, i, j, q, ids):
    """Indices refer to saved inclusive prefixes p_1 through p_n. Get (i,j]."""
    a, b, _ = q
    left = z[ids, i - 1].astype(float)
    h = z[ids, j - 1].astype(float)
    v = (vector(h) - vector(left)) * unit(-a * i - b * left[:, 0])
    return pack(h[:, 0] - left[:, 0], h[:, 1] - left[:, 1], v)


def direct(x, q):
    a, b, k = q
    d, g, r, w = np.moveaxis(x, -1, 0)
    n = x.shape[1]
    c = d.cumsum(1)
    v = (r + 1j * (w + k * d)) * unit(a * np.arange(1, n + 1) + b * c)
    return pack(c[:, -1], g.sum(1), v.sum(1))


def restore(z, q):
    a, b, k = q
    c = z[..., 0].astype(float)
    pc = np.pad(c[:, :-1], ((0, 0), (1, 0)))
    o = pc + np.diff(z[..., 1].astype(float), prepend=0)
    v = np.diff(vector(z), prepend=0) * unit(-a * np.arange(1, z.shape[1] + 1) - b * c)
    w = v.imag - k * (c - pc)
    m = (o + c + w) * 0.5
    return np.stack([o, m + 0.5 * v.real, m - 0.5 * v.real, c], axis=-1)


def fixed(x):
    # W + A_dt prefix in 251. Both endpoints are needed, no direct internal access.
    d, g, r, w = np.moveaxis(x, -1, 0)
    t = np.arange(1, x.shape[-2] + 1)
    c = d.cumsum(1)
    f = (w + c - t * d).cumsum(1)
    return np.stack([c, g.cumsum(1), r.cumsum(1), f], axis=-1).astype(np.float32)


def fixed_span(z, i, j, ids):
    left = z[ids, i - 1].astype(float)
    h = z[ids, j - 1].astype(float)
    return np.column_stack(
        [h[:, 0] - left[:, 0], h[:, 3] - left[:, 3] - left[:, 0] * j + h[:, 0] * i]
    )


def anchor_only(x):
    return np.column_stack([np.ones(len(x)), x[:, 0]])


def residual(y, d):
    a = anchor_only(d)
    return y - a @ np.linalg.lstsq(a, y, rcond=None)[0]


def ceiling(y, d):
    r = residual(y, d)
    s = np.linalg.eigvalsh(r.T @ r)
    return float(s[-2:].sum() / s.sum())


def fit(x, y, limit=None):
    # x consists of total close displacement and the remaining reads.
    a = anchor_only(x)
    r = x[:, 1:]
    u = residual(r, x)
    weights = np.linalg.lstsq(u, residual(y, x), rcond=1e-10)[0]
    if limit is not None and limit < r.shape[1]:
        dirs = np.linalg.svd(u @ weights, full_matrices=False)[2][:limit]
        weights = weights @ dirs.T @ dirs
    h = np.linalg.lstsq(a, y - r @ weights, rcond=1e-10)[0]
    return np.vstack([h, weights])


def predict(x, h):
    return h[0] + x @ h[1:]


def ratio(y, x, hat):
    return float(1 - np.square(y - hat).sum() / np.square(residual(y, x)).sum())


def rotate_inputs(x, q):
    return direct(x, q)[:, [0, 2, 3]]
