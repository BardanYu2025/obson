"""Eight predeclared arithmetic competitors. No label functions, fitted directions or model scores."""

import numpy as np
from .address import quotes
from .search import price_vector
from .universe import EXTRA

SCALES = (8, 32, 128)


def continuous(z, previous):
    end = z[:, :, 3]
    parts = []
    for w in SCALES:
        first = z[:, ::w, 0].copy()
        last = end[:, w - 1 :: w]
        if previous:
            first[:, 1:] = last[:, :-1]
        y = np.log(last / first)
        y -= y.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(y, axis=1, keepdims=True)
        parts.append(y / np.where(norm > 0, norm, 1))
    return np.concatenate(parts, axis=1)


def fixed(k, z):
    assert z.shape[1:] == (512, 4) and np.all(z > 0)
    if k in ("previous_close", "first_open"):
        return continuous(z, k == "previous_close")
    if k == "activity":
        log = np.log(z / 1e4) * 1e4
        x = log - log[:, :1, :1]
        w = x[:, :, 1] - x[:, :, 2]
        w[:, 1:] += abs(x[:, 1:, 0] - x[:, :-1, 3])
        return np.sqrt(np.maximum(w, 0))
    x = price_vector(z).reshape(len(z), 512, 4)
    if k == "fields":
        y = x.copy()
        y[:, :, 1:] -= x[:, :, :1]
        return y.reshape(len(z), -1)
    if k == "centered":
        return (x - x.mean(1, keepdims=True, dtype="f8")).reshape(len(z), -1)
    if k == "steps":
        return np.diff(x, axis=1, prepend=np.zeros_like(x[:, :1])).reshape(len(z), -1)
    c = x[:, :, 3].astype("f8")
    if k == "summary":
        return np.stack(
            [
                c[:, -1],
                x[:, :, 1].max(1),
                x[:, :, 2].min(1),
                c.mean(1),
                abs(np.diff(c, axis=1)).sum(1) / 512,
            ],
            axis=1,
        )
    if k == "linear":
        out = []
        for w in SCALES:
            s = c.reshape(len(c), -1, w)
            for y in (
                s[:, :, w // 2 :].mean(2) - s[:, :, : w // 2].mean(2),
                np.diff(s.mean(2), axis=1),
            ):
                out.append(y / np.sqrt(y.shape[1]))
        return np.concatenate(out, axis=1)
    raise KeyError(k)


def vectors(k, tape, idx):
    if k not in EXTRA:
        raise ValueError("not a locked price control")
    return np.concatenate(
        [
            fixed(k, quotes(tape, idx.offsets[i : i + 256]))
            for i in range(0, len(idx.offsets), 256)
        ]
    )
