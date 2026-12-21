"""Lossless integer transport only. No network or change to embedding coordinates."""

import numpy as np


def symbols(z, upper=False):
    x = np.asarray(z, dtype=np.int64)
    if x.shape[1:] != (512, 4):
        raise ValueError("expected complete records")
    v, u = x[:, :, :2], x[:, :, 2:]
    if upper:
        y = np.concatenate((2 * (np.abs(v) + 256), u + 512), axis=2)
    else:
        y = np.concatenate((np.where(v >= 0, 2 * v, -2 * v - 1), u + 256), axis=2)
    if y.min() < 0 or y.max() >= 2**24:
        raise ValueError("unsupported")
    return y


def lengths(y):
    # Per-field header chooses k at minimum length. Unary quotient capped at 15.
    best = np.full((len(y), 4), 10**7, dtype=np.int64)
    param = np.zeros_like(best)
    for k in range(6, 16):
        q = y >> k
        n = np.where(q >= 15, 15 + 24, q + 1 + k).sum(1)
        param = np.where(n < best, k, param)
        best = np.minimum(best, n)
    return 4 + (best.sum(1) + 7) // 8, param


def encode(z):
    y = symbols(z[None])
    size, k = lengths(y)
    n = int(size[0])
    seq = []
    for col, width in zip(y[0].T, k[0].tolist()):
        for t in col.tolist():
            h = t >> width
            if h >= 15:
                seq.append("1" * 15 + format(t, "024b"))
            else:
                seq.append("1" * h + "0" + format(t % (1 << width), f"0{width}b"))
    bits = "".join(seq)
    bits += "0" * (-len(bits) % 8)
    payload = int(bits, 2).to_bytes(len(bits) // 8, "big")
    header = int("".join(format(i, "04b") for i in k[0]), 2)
    assert len(payload) + 4 == n
    return n.to_bytes(2, "big") + header.to_bytes(2, "big") + payload


def decode(buf):
    if len(buf) < 4 or len(buf) != int.from_bytes(buf[:2], "big"):
        raise ValueError("wrong length")
    p = int.from_bytes(buf[2:4], "big")
    s = "".join(format(t, "08b") for t in buf[4:])
    i = 0
    raw = np.zeros((512, 4), np.int64)
    for j in range(4):
        k = (p >> (12 - 4 * j)) & 15
        if k < 6:
            raise ValueError("bad k")
        for row in range(512):
            r = 0
            while r < 15 and i < len(s) and s[i] == "1":
                i += 1
                r += 1
            if r < 15:
                i += 1
            n = k if r < 15 else 24
            if i + n > len(s):
                raise ValueError("truncated")
            raw[row, j] = int(s[i : i + n], 2) + (r << k if r < 15 else 0)
            i += n
    if len(s) - i > 7 or "1" in s[i:]:
        raise ValueError("bad padding")
    t = raw[:, :2]
    raw[:, :2] = np.where(t % 2 == 0, t // 2, -1 - t // 2)
    raw[:, 2:] -= 256
    return raw
