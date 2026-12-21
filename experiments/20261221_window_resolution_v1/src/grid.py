"""Uniform log-price lattice. No neural arithmetic and no reference outside the window."""

import numpy as np


def codes(p):
    # p: full log OHLC in basis points. Quantize levels once, BEFORE differencing.
    if not np.isfinite(p).all() or np.max(abs(p)) > 1e7:
        raise ValueError("log quote out of range")
    o, h, low, c = np.rint(p * 100).astype(np.int64).transpose(2, 0, 1)
    prev = np.column_stack((o[:, 0], c[:, :-1]))
    q = np.stack((c - prev, o - prev, h - np.maximum(o, c), np.minimum(o, c) - low), -1)
    if q[:, :, 2:].min() < 0 or np.max(abs(q)) >= (1 << 22):
        raise ValueError("bad shape or unsupported range")
    return q, o[:, 0]


def restore(q, anchor):
    c = anchor[:, None] + q[:, :, 0].cumsum(1)
    o = np.column_stack((anchor, c[:, :-1])) + q[:, :, 1]
    return np.stack(
        (o, np.maximum(o, c) + q[:, :, 2], np.minimum(o, c) - q[:, :, 3], c), -1
    )


def move(q, anchor):
    # Recompute just the first feature at the new left boundary. Keep its body.
    x = np.zeros_like(q)
    x[:, :-1] = q[:, 1:]
    x[:, 0, 0] -= x[:, 0, 1]
    x[:, 0, 1] = 0
    return x, anchor + q[:, 0, 0] + q[:, 1, 1]


def pack(z):
    # Fixed 11-bit body + one signed 24-bit extension for each escape in order.
    y = np.asarray(z)
    if y.size != 2048 or y.dtype.kind != "i" or y.min() < -8388608 or y.max() > 8388607:
        raise ValueError("invalid vector")
    y = y.astype(np.int64).reshape(-1)
    flag = (y < -1023) | (y > 1023)
    head = np.where(flag, 1024, y)
    bits = ((head[:, None] >> np.arange(11)) & 1).astype("u1")
    extra = (y[flag, None] >> np.arange(0, 24, 8)).astype("u1")
    return np.packbits(bits).tobytes() + extra.tobytes()


def unpack(buf):
    raw = np.frombuffer(buf, np.uint8)
    if len(raw) < 2816:
        raise ValueError("truncated")
    z = (
        np.unpackbits(raw[:2816]).reshape(-1, 11).astype(np.int64) << np.arange(11)
    ).sum(1)
    flag = z == 1024
    if len(raw) != 2816 + 3 * int(flag.sum()):
        raise ValueError("escape length")
    val = (raw[2816:].reshape(-1, 3).astype(np.int64) << np.arange(0, 24, 8)).sum(1)
    z = (z + 1024) % 2048 - 1024
    z[flag] = (val + 8388608) % 16777216 - 8388608
    return z.reshape(512, 4)


def turns(c, threshold=0.5):
    d = np.diff(c, axis=-1)
    return (d[:, :-1] > threshold).astype(int) * (d[:, 1:] < -threshold) - (
        d[:, :-1] < -threshold
    ).astype(int) * (d[:, 1:] > threshold)
