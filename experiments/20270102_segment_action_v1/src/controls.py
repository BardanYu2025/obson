"""Small known worlds. The relation is not exposed to the fit."""

from itertools import product
import numpy as np
from action import fields, signature, prices, training_fit, read_price, encode, join
from base import ensure


def world():
    a, c, e = np.array(list(product([-1, 1], repeat=3))).T[:, :, None]
    b = a * c + e
    d = b * np.array([1, -1, -1, 1])
    g = a * np.array([1, -1, -1, 1])
    r = 10 + c * np.array([1, -3, 3, -1])
    # Join to an initial flat bar. This first bar is not part of the four-step query.
    close = d.cumsum(1)
    o = close - d + g
    center = (close + o + e) * 0.5
    p = np.stack((o, center + r / 2, center - r / 2, close), -1)
    return np.pad(p, ((0, 0), (1, 0), (0, 0))), b[:, 0]


def demonstration():
    p, b = world()
    o, h, low, c = p.transpose(2, 0, 1)
    ensure(
        (h >= np.maximum(o, c)).all() and (low <= np.minimum(o, c)).all(),
        "synthetic geometry",
    )
    x = fields(p)[:, 1:]
    vals = signature(x)[:, -1, 3:]
    y = p[:, 1:4, 3]
    q, curve, scores = training_fit(vals, y, list(range(7)))
    _, _, clock = training_fit(vals, y, [0, 3, 5, 6])
    ensure(np.max(np.abs((vals @ q)[:, None] * curve - y)) < 1e-9, "missing product")
    ensure(abs(clock[0] - 0.5) < 1e-9, "clock ceiling")
    zl = encode(signature(x[:, :1])[:, -1], q, float)
    zr = encode(signature(x[:, 1:])[:, -1], q, float)
    joined = join(zl, 1, zr, 3, q)
    ensure(np.allclose(joined, encode(signature(x)[:, -1], q, float)), "compose")
    z = encode(signature(fields(p)), q)
    error = abs(read_price(z, q) - p).max()
    ensure(
        error < 1.0e-4 and np.allclose(prices(np.exp(p / 1e4)), p), "synthetic prices"
    )
    # All four sign pairs at fixed e, direct sign on first reconstructed close.
    out = joined[:, 3] * curve[0]
    contrast = out[0] - out[2] - out[4] + out[6]
    ensure(abs(contrast - 4) < 1e-8 and np.allclose(out, b), "interaction")
    return dict(
        q=q.tolist(),
        clock=float(clock[0]),
        joint=float(scores[0]),
        max_bp=float(error),
        contrast=float(contrast),
    )
