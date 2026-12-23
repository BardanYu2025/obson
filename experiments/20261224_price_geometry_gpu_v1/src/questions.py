"""Pure price arithmetic and independent labels."""

import numpy as np


def cross(a, b, c, d):
    return (
        np.sign(a - b)
        * np.sign(c - d)
        * np.maximum(
            0,
            np.minimum(np.maximum(a, b), np.maximum(c, d))
            - np.maximum(np.minimum(a, b), np.minimum(c, d)),
        )
    )


def interactions(x, span):
    # x is positive OHLC, in units of 1/10000 of a quote.
    y = x.reshape(-1, 4, span // 4, 4)
    top = y[:, :, :, 1].max(2)
    bottom = y[:, :, :, 2].min(2)
    return np.stack(
        [cross(*v.T) for v in (np.log(top) * 10000, -np.log(bottom) * 10000)], 1
    )


def first_hit(x):
    a = x[:, :256]
    h, low = a[:, :, 1], a[:, :, 2]
    hi, lo = h.argmax(1), low.argmin(1)
    unique = ((h == h.max(1, keepdims=True)).sum(1) == 1) & (
        (low == low.min(1, keepdims=True)).sum(1) == 1
    )
    cell = np.where(
        hi == lo, -1, 2 * (a[:, -1, 3] >= a[:, 0, 0]).astype(int) + (hi < lo)
    )
    return cell, unique
