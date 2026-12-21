"""State is only a relative-price record. Never feed anchors, contract or time to a model."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from .address import B, N, W, parents
from .identity import CFG, SOURCE, read, sha


def market(work):
    cache = Path(
        os.environ.get("BABEL_CACHE", "/root/autodl-tmp/babel-event-memory-v3/cache")
    )
    if not (cache / "catalog.json").is_file():
        cache = work / "cache"
        if not (cache / "catalog.json").is_file():
            from .prepare import prepare

            prepare(Path(os.environ["BABEL_DATA"]), cache)
    for p, h in SOURCE["cache"].items():
        if sha(cache / p) != h:
            raise ValueError(f"wrong cache {cache / p}")
    meta = read(cache / "catalog.json")
    assert (
        meta["inputs"] == SOURCE["inputs_hash"]
        and meta["design"] == SOURCE["design_hash"]
    )
    print("Verified immutable cache", cache, flush=True)
    return np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    ), meta["runs"]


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


def collect(a, runs, region):
    if region not in ("train", "calibration", "development"):
        raise ValueError(region)
    rows = parents(a, runs, region)
    ix = np.array([r[3:5] for r in rows], dtype="i8")
    pr = np.array([r[0] for r in rows])
    for product in np.unique(pr):
        t = np.sort(a["m"][ix[pr == product].reshape(-1, 1) + np.arange(N)].ravel())
        assert np.all(np.diff(t) > 0)
    for s in range(0, len(rows), 128):
        k = ix[s : s + 128, :, None] + np.arange(N)
        time = a["m"][k]
        lags = np.array([r[5] for r in rows[s : s + 128]])
        assert np.all(time[:, 1] - time[:, 0] == W * lags[:, None])
        assert np.all(time[:, 1, 0] > time[:, 0, -1])
        assert np.all(time // B == time[:, 0, 0, None, None] // B)
    raw = 1.0e4 * np.log(a["x"][ix[:, :, None] + np.arange(N), :4])
    return Panel(rows, raw)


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


def plan(seed, n):
    rng = np.random.default_rng(seed)
    count = CFG["steps"] * CFG["pairs"]
    if n < CFG["pairs"] or n * 224 < count:
        raise ValueError("too few training parents")
    # Balanced visits. No repeated parent across a batch boundary and no repeated offset.
    chunks = []
    for epoch in range((count + n - 1) // n):
        order = rng.permutation(n)
        k = len(chunks) * n % CFG["pairs"]
        if k:
            while np.intersect1d(chunks[-1][-k:], order[: CFG["pairs"] - k]).size:
                order = rng.permutation(n)
        chunks.append(order)
    idx = np.concatenate(chunks)[:count]
    base = rng.integers(0, 224, n)
    offsets = (base[idx] + 53 * (np.arange(count) // n)) % 224
    if len(chunks) > 224:
        raise ValueError("too many visits")
    w = np.tile(np.array([4, 8, 16, 32]), CFG["steps"] // 4).repeat(CFG["pairs"])
    # One cut and suffix length per pair, identical for the two siblings.
    fields = np.column_stack(
        [idx, offsets, rng.integers(2, 513, count), w, rng.integers(1, 512 // w - 1)]
    )
    return fields.reshape(CFG["steps"], CFG["pairs"], 5).astype("i8")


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
