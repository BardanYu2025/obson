"""Timelines matched by two disjoint, independently encoded examples."""

import numpy as np


def normal(x):
    return x / np.maximum(1.0e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def read(z, ix):
    return z[np.arange(len(z))[:, None, None], ix]


def match(a, b, width):
    def compact(x):
        s = x.reshape(len(x), 2, x.shape[-2] // width, width, -1).mean(3)
        return normal((s - s.mean(2, keepdims=True)).reshape(len(x), 2, -1))

    a, b = compact(a), compact(b)
    gap = ((a[:, 1] - a[:, 0]) * (b[:, 1] - b[:, 0])).sum(-1)
    return (1 + np.sign(gap.round(10))) * 0.5


def controls(x, y):
    # fixed controls get the raw OHLC, never the hidden rates
    def maps(v):
        o, h, l, c = np.moveaxis(v, -1, 0)
        body = c - o
        switches = np.sign(body[:, :, 1:] * body[:, :, :-1])
        return dict(
            range=(h - l)[..., None],
            body=body[..., None],
            close=c[..., None],
            sign_repeat=np.pad(switches, ((0, 0), (0, 0), (1, 0)))[..., None],
            candles=v - v[..., :1],
        )

    u, w = maps(x), maps(y)
    return {k: match(v, w[k], 8) for k, v in u.items()}


def ci(v):
    g = np.random.default_rng(27201)
    return [
        float(v.mean()),
        *np.quantile(
            v[g.integers(0, len(v), (5000, len(v)))].mean(1), [0.005, 0.995]
        ).tolist(),
    ]
