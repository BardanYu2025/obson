"""One 3,072 byte record. The quote anchor and model identity are external."""

import numpy as np

N = 512
S = 160
R = 2048


def pack(codes):
    if not np.issubdtype(codes.dtype, np.integer) or codes.shape[1:] != (N, 4):
        raise ValueError("expected B x 512 x 4 integers")
    if codes.min() < -R or codes.max() >= R:
        raise OverflowError("not a signed 12-bit value")
    q = codes.astype(np.int32).reshape(len(codes), -1, 2) & 4095
    a, b = q[..., 0], q[..., 1]
    return (
        np.stack([a & 255, (a >> 8) | ((b & 15) << 4), b >> 4], -1)
        .astype("u1")
        .reshape(len(codes), 3072)
    )


def unpack(buf):
    if buf.dtype != np.uint8 or buf.shape[1:] != (3072,):
        raise ValueError("bad record size")
    a, b, c = buf.reshape(len(buf), -1, 3).astype(np.int32).transpose(2, 0, 1)
    u = np.stack([a | ((b & 15) << 8), (b >> 4) | (c << 4)], -1)
    return (((u + R) % 4096) - R).astype(np.int16).reshape(len(buf), N, 4)


def rounded(x):
    u = np.rint(np.arcsinh(x) * S)
    if not np.isfinite(u).all() or np.max(np.abs(u)) > R - 1:
        raise OverflowError("reject window, price outside contract")
    return u.astype(np.int16)


def restore(u):
    return np.sinh(u.astype(float) / S)


def encode(p, m=None):
    """Input log OHLC, full precision. No global scale and no hidden carry."""
    if p.shape[1:] != (N, 4):
        raise ValueError("bad input shape")
    if m is None:
        m = np.ones((len(p), N), bool)
    if m.dtype != bool or m.shape != p.shape[:2]:
        raise ValueError("bad mask")
    clear = np.where(m[:, :, None], p, 0.0).astype(float)
    o, h, l, c = clear.transpose(2, 0, 1)
    shape = np.stack([h - np.maximum(o, c), np.minimum(o, c) - l], -1)
    if shape.min() < -1.0e-9:
        raise ValueError("invalid OHLC")
    # One recurrence. Keep the reconstructed previous close, never a hidden one.
    prev = np.zeros(len(p))
    q = np.empty((N, len(p), 4), np.int16)
    target = np.empty((N, len(p), 2))
    for i in range(N):
        base = np.where(m[:, i - 1], prev, o[:, i]) if i else o[:, i]
        target[i, :, 0] = np.where(m[:, i], c[:, i] - base, 0.0)
        target[i, :, 1] = np.where(m[:, i], o[:, i] - base, 0.0)
        q[i, :, :2] = rounded(target[i])
        prev = base + restore(q[i, :, 0])
    q[:, :, 2:] = rounded(shape).transpose(1, 0, 2)
    return q.transpose(1, 0, 2).copy()


def decode(q, anchor):
    # Caller provides one open per continuous run. For the masked question
    # decode only visible within-block changes, never hidden price levels.
    u = restore(q)
    close = anchor[:, None] + np.cumsum(u[:, :, 0], 1)
    op = np.column_stack([anchor, close[:, :-1]]) + u[:, :, 1]
    return np.stack(
        [
            op,
            np.maximum(op, close) + u[:, :, 2],
            np.minimum(op, close) - u[:, :, 3],
            close,
        ],
        2,
    )


def limits(q):
    # A posteriori bound from the transmitted cell, not the true price.
    a = np.abs(q.astype(float)) / S
    b = np.sinh(a + 0.5 / S) - np.sinh(a)
    body = np.maximum(b[:, :, 0], b[:, :, 1])
    return np.stack([b[:, :, 1], body + b[:, :, 2], body + b[:, :, 3], b[:, :, 0]], -1)
