import numpy as np
import torch
import hashlib
from .identity import CFG


def digest(v):
    a = np.ascontiguousarray(v)
    return hashlib.sha256(
        (str(a.shape) + str(a.dtype)).encode() + a.tobytes()
    ).hexdigest()


def clear(q, m):
    x = q * m[:, :, None]
    reset = m[:, 1:] & ~m[:, :-1]
    x[:, 1:, 0] -= x[:, 1:, 1] * reset
    x[:, 1:, 1] *= ~reset
    return x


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
