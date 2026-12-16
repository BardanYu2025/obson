"""Integer price storage. Chart metadata and training labels never enter read()."""

import numpy as np
import torch
from .identity import CFG
from .data import raw


def integer(q):
    v = q * 10000.0
    p = np.rint(v)
    if (
        not np.isfinite(v).all()
        or (np.abs(v - p) > 1e-5).any()
        or p.min() <= 0
        or p.max() >= 2**52
    ):
        raise ValueError("bad quote")
    x = p.astype("i8")
    o, h, low, c = x.transpose(2, 0, 1)
    if (h < np.maximum(o, c)).any() or (low > np.minimum(o, c)).any():
        raise ValueError("bad envelope")
    return x


def grid(x):
    a = x - x[:, :1, :1]
    return np.maximum(1, np.gcd.reduce(np.abs(a).reshape(len(a), -1), axis=1))


def store(q):
    if (
        q.dtype != np.int64
        or q.ndim != 3
        or q.shape[-1] != 4
        or not 1 <= q.shape[1] <= 512
    ):
        raise ValueError("expected integer chart")
    a = (q - q[:, :1, 3:4]) // grid(q)[:, None, None]
    _, hi, lo, c = a.transpose(2, 0, 1)
    z = np.empty_like(c, dtype="u1")
    last = np.zeros(len(q), dtype="i8")
    for j, target in enumerate(c.T):
        d = np.clip(target - last, -8, 7)
        z[:, j] = (d + 8) * 16
        last += d
    z += ((np.minimum(hi - c, 3) * 4) + np.minimum(c - lo, 3)).astype("u1")
    return z


def values(code):
    """Relative [C,H,L], with no side channels."""
    c = ((code // 16).astype("i8") - 8).cumsum(1)
    return np.stack((c, c + code // 4 % 4, c - code % 4), -1)


def decode_inputs(code):
    # Inclusive sum in integers (bounded by 512 x 8), no differentiable scan.
    z = code.long()
    if code.dtype != torch.uint8:
        raise ValueError("expected bytes")
    c = ((z // 16) - 8).cumsum(1)
    return torch.stack([c, z // 4 % 4, z % 4], -1).float()


def masks(step):
    # Two different interior holes. Their locations are deterministic and arm independent.
    a = 32 + (step * 73) % 160
    return a, 512 - CFG["mask"] - a


def visible(q, start):
    width = CFG["mask"]
    left, right = q[:, :start], q[:, start + width :]
    out = np.full(q.shape[:2], 128, dtype="u1")
    out[:, :start] = store(left)
    out[:, start + width :] = store(right)
    # Only the target may see the hidden prices. Reference scale from left piece.
    label = (q[:, start : start + width, [3, 1, 2]] - left[:, -1:, 3:4]) / grid(left)[
        :, None, None
    ]
    return out, np.arcsinh(label).astype("f4")


def describe(q):
    c = q[:, :, 3]
    ref = c[:, -1:]
    f = c[:, :-1] > ref
    j = np.arange(1, c.shape[1])
    stay = (j - np.maximum.accumulate(j * ~f, 1)).max(1)
    times = f[:, 0].astype(int) + (f[:, 1:] & ~f[:, :-1]).sum(1)
    h = q[:, :, 1].max(1)
    low = q[:, :, 2].min(1)
    span = np.maximum(1, h - low)
    return np.column_stack(
        [
            f.mean(1),
            stay / c.shape[1],
            np.log1p(times),
            (c[:, -1] - low) / span,
            (c[:, -1] - c[:, 0]) / span,
            np.sign(q[:, :, 2].argmin(1) - q[:, :, 1].argmax(1)),
        ]
    )


def batch_arrays(q, first, last, step):
    if q.shape != (96, 513, 4):
        raise ValueError("locked batch of 96")
    a, b = q[:, :-1], q[:, 1:]
    x = np.concatenate([a, b])
    y = (x[:, :, [3, 1, 2]] - x[:, :1, 3:4]) // grid(x)[:, None, None]
    if np.abs(y).max() >= 2**23:
        raise ValueError("float32 precision")
    p, v = zip(*(visible(b, i) for i in masks(step)), strict=True)
    allowed = (
        (first[:, None] > last[None, :])
        | (last[:, None] < first[None, :])
        | np.eye(96, dtype=bool)
    )
    if not (allowed.sum(1) >= 2).all():
        raise ValueError("no contrastive negatives")
    return dict(
        code=store(x),
        truth=y.astype("f4"),
        masked=np.concatenate(p),
        fill=np.concatenate(v),
        valid=allowed,
        delta=(describe(b) - describe(a)).astype("f4"),
    )


def batch(bars, idx, step, device):
    q = integer(raw(bars, idx))
    arrays = batch_arrays(q, bars["m"][idx], bars["m"][idx + 512], step)
    return {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}
