"""State is only a relative-price record. Never feed anchors, contract or time to a model."""

import hashlib
import numpy as np
import torch
from .address import N


def digest(v):
    a = np.ascontiguousarray(v)
    return hashlib.sha256(
        (str(a.shape) + str(a.dtype)).encode() + a.tobytes()
    ).hexdigest()


def pack_grid(p):
    if np.max(abs(p)) >= 2**30:
        raise ValueError("level range")
    o, h, lw, c = np.moveaxis(p, -1, 0)
    prev = np.concatenate([o[..., :1], c[..., :-1]], -1)
    q = np.stack([c - prev, o - prev, h - c, c - lw], -1)
    if (
        np.max(abs(q)) >= 2**22
        or np.any(h < np.maximum(o, c))
        or np.any(lw > np.minimum(o, c))
    ):
        raise ValueError("invalid fields or out of range")
    return q.astype("i4")


def prices(q, anchor):
    r, g, u, d = np.moveaxis(q.astype("i8"), -1, 0)
    c = anchor[..., None] + r.cumsum(-1)
    return np.stack([c - r + g, c + u, c - d, c], -1)


class Panel:
    def __init__(self, rows, raw):
        self.rows = rows
        self.block = np.array([r[2] for r in rows], dtype="i8")
        self.product = np.array([r[0] for r in rows])
        self.starts = np.array([r[3:5] for r in rows], dtype="i8")
        if raw.shape != (len(rows), 2, N, 4) or not np.isfinite(raw).all():
            raise ValueError("panel")
        self.grid = np.rint(raw * 100).astype("i8")
        self.q = pack_grid(self.grid)
        self.err = float(np.max(abs(raw - self.grid / 100)))
        assert np.array_equal(prices(self.q, self.grid[:, :, 0, 0]), self.grid)
        self.raw = raw

    def sub(self, indices):
        return Panel([self.rows[i] for i in indices], self.raw[indices])

    def __len__(self):
        return len(self.rows)


def clear(q, m):
    x = q * m[:, :, None]
    reset = m[:, 1:] & ~m[:, :-1]
    x[:, 1:, 0] -= x[:, 1:, 1] * reset
    x[:, 1:, 1] *= ~reset
    return x


def drop(q):
    y = q.roll(-1, 1)
    y[:, 0, 0] -= y[:, 0, 1]
    y[:, 0, 1] = 0
    y[:, -1] = 0
    return y


def gather(q, ids, offset, length=512):
    # Each address has two sides. Only the first bar needs re-anchoring.
    col = offset[:, None] + torch.arange(length, device=q.device)
    x = (
        q[
            ids[:, None, None],
            torch.arange(2, device=q.device)[None, :, None],
            col[:, None, :],
        ]
        .flatten(0, 1)
        .float()
    )
    x[:, 0, 0] -= x[:, 0, 1]
    x[:, 0, 1] = 0
    return x


def batch(q, spec):
    ids, off, length, w, cut = spec.unbind(1)
    x = gather(q, ids, off)
    t = torch.arange(512, device=q.device)[None]
    visible = (t // w[:, None] != cut[:, None]).repeat_interleave(2, 0)
    m = (t >= 512 - length[:, None]).repeat_interleave(2, 0)
    return x, clear(x, m), m, visible
