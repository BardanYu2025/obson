"""Analytic price coordinates. Chronology from the action of one segment on another."""

import numpy as np
from base import ensure

LEFT, RIGHT = np.triu_indices(4, 1)


def wedge(a, b):
    # Order fields [d,g,r,time], pairs dg,dr,dt,gr,gt,rt.
    return a[..., LEFT] * b[..., RIGHT] - a[..., RIGHT] * b[..., LEFT]


def lift(s, n):
    return np.concatenate(
        [s, np.broadcast_to(np.asarray(n)[..., None], s.shape[:-1] + (1,))], axis=-1
    )


def fields(p):
    """p has four relative log prices in bp, first open zero."""
    o, h, low, c = np.moveaxis(p, -1, 0)
    prev = np.concatenate([o[..., :1], c[..., :-1]], axis=-1)
    return np.stack((c - prev, o - prev, h - low, h + low - o - c), axis=-1)


def signature(x):
    s = np.cumsum(x, axis=-2)
    t = lift(s[..., :3], np.arange(1, x.shape[-2] + 1))
    v = lift(x[..., :3], 1)
    return np.concatenate((s, np.cumsum(wedge(t, v), axis=-2)), axis=-1)


def encode(sig, q, dtype=np.float32):
    return np.concatenate(
        (sig[..., :3], (sig[..., 3:] @ q)[..., None]), axis=-1
    ).astype(dtype)


def join(a, na, b, nb, q):
    y = a.astype(float) + b
    y[..., 3] += wedge(lift(a[..., :3], na), lift(b[..., :3], nb)) @ q[1:]
    return y


def between(a, na, b, nb, q):
    """Left subtraction. Inputs are the two saved 4-vectors, plus positions."""
    return join(-a.astype(float), -np.asarray(na), b, nb, q)


def read_price(z, q):
    n = z.shape[-2]
    p = np.concatenate([np.zeros_like(z[..., :1, :]), z[..., :-1, :]], axis=-2)
    step = between(p, np.arange(n), z, np.arange(1, n + 1), q)
    ensure(abs(q[0]) > 0, "singular fourth channel")
    w = step[..., 3] / q[0]
    o = p[..., 0].astype(float) + step[..., 1]
    c = z[..., 0].astype(float)
    center = 0.5 * (w + o + c)
    return np.stack(
        [o, center + step[..., 2] * 0.5, center - step[..., 2] * 0.5, c], axis=-1
    )


def training_fit(x, y, idx):
    """Globally best rank-one least-squares (no intercept). x contains [w,dg,dr,dt,gr,gt,rt]."""
    a = x[:, idx]
    u, s, v = np.linalg.svd(a, full_matrices=False)
    keep = s > s[0] * np.finfo(float).eps * max(a.shape)
    ensure(keep.any(), "empty features")
    # If the design lacks a direction it cannot influence the price solution.
    p, val, _ = np.linalg.svd(u[:, keep].T @ y, full_matrices=False)
    q = np.zeros(x.shape[1])
    q[idx] = v[keep].T @ (p[:, 0] / s[keep]) * np.sqrt(len(a))
    h = a @ q[idx]
    curve = h @ y / len(a)
    ensure(abs(h @ h / len(a) - 1) < 1.0e-8, "scale")
    if curve.sum() < 0:
        q = -q
        curve = -curve
    return q, curve, val**2 / (y * y).sum()


def prices(bars):
    return np.log(bars / bars[..., :1, :1]) * 1.0e4


def truth(p, ix, n):
    ids, lo = ix[:, 0], ix[:, 1]
    clip = p[ids[:, None], lo[:, None] + np.arange(n)]
    c0 = p[ids, lo - 1, 3]
    c1 = clip[:, -1, 3]
    line = c0[:, None] + (c1 - c0)[:, None] * (np.arange(1, n + 1) / n)
    full = clip[:, :, 3] - line
    y = full[:, n // 32 - 1 :: n // 32][:, :-1]
    inside = full[:, :-1]
    extensive = clip[:, :, 1].max(1) + clip[:, :, 2].min(1) - c0 - c1
    count = sign(inside).sum(1)
    # Same scalar access cap. Only two boundaries and six interior closes.
    loc = np.rint(np.arange(1, 7) * n / 7).astype(int) - 1
    rr = (
        p[ids[:, None], lo[:, None] + np.r_[-1, loc, n - 1], 3]
        .astype(np.float32)
        .astype(float)
    )
    raw = (rr[:, 1:-1] - rr[:, :1] - (rr[:, -1:] - rr[:, :1]) * ((loc + 1) / n)).sum(1)
    return y, sign(count), sign(extensive), sign(raw)


def sign(x):
    return np.sign(x) * (np.abs(x) > 1.0e-8)
