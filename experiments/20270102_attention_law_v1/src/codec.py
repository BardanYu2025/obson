"""Reversible synthetic quotation format with a single shared integer transition."""

import numpy as np
import struct
from base import ensure

M = 4096
L = 1 << 30
HEADER = struct.Struct("<IHHHH")


def compose(x, anchor, tick, extra):
    a = anchor[:, None]
    t = tick[:, None]
    gap = 2 * (x >> 3) - 1
    body = 2 * ((x >> 2) & 1) - 1
    u = ((x >> 1) & 1) + extra
    d = x & 1
    c = a + np.cumsum(t * (gap + body), axis=1)
    o = c - t * body
    h = np.maximum(o, c) + u * t
    low = np.minimum(o, c) - d * t
    return np.stack((o, h, low, c), axis=-1)


def parse(bars, anchor, tick):
    o, h, lo, c = bars.transpose(2, 0, 1)
    prev = np.column_stack((anchor, c[:, :-1]))
    v = np.stack((o - prev, c - o, h - np.maximum(o, c), np.minimum(o, c) - lo), -1)
    unit = tick[:, None, None]
    ensure((lo > 0).all() and (unit > 0).all() and (v % unit == 0).all(), "tick")
    g, b, u, d = (v // unit).transpose(2, 0, 1)
    ensure(
        (np.abs(g) == 1).all()
        and (np.abs(b) == 1).all()
        and (u >= 0).all()
        and (d >= 0).all()
        and (d <= 1).all(),
        "alphabet",
    )
    x = 8 * (g > 0) + 4 * (b > 0) + 2 * (u % 2) + d
    return x, u - u % 2


def serialize(w):
    ensure(w.shape == (16, 16, 2) and np.min(w) >= 0 and np.max(w) <= M, "kernel")
    return w.astype("<u2").tobytes()


def load(data):
    ensure(len(data) == 1024, "table")
    return np.frombuffer(data, dtype="<u2").reshape(16, 16, 2).astype(np.int64)


def advance(counts, keys, w):
    # counts and key only, never the answer or the remaining message.
    cur = w[keys]
    hit = M + (cur[:, :, 0] * counts[:, :, 1] + cur[:, :, 1] * counts[:, :, 0]).sum(1)
    total = 2 * M + (
        (cur[:, :, 0] + cur[:, :, 1]) * (counts[:, :, 0] + counts[:, :, 1])
    ).sum(1)
    return np.clip((M * hit + total // 2) // total, 1, M - 1)


def probs(x, w):
    n, t = x.shape
    row = np.arange(n)
    counts = np.zeros((n, 16, 2), np.int64)
    pr = np.full((n, t), M // 2, np.int64)
    for i in range(1, t):
        k = x[:, i - 1]
        pr[:, i] = advance(counts, k, w)
        counts[row, k, (x[:, i] >> 2) & 1] += 1
    return pr


def encode(bars, anchor, tick, data):
    x, extra = parse(bars, anchor, tick)
    pr = probs(x, load(data))
    n, t = x.shape
    ensure(1 <= t <= 512, "width")
    y = (x >> 2) & 1
    freq = np.where(y, pr, M - pr)
    storage = np.empty((n, t), "<u2")
    count = np.zeros(n, np.int64)
    s = np.full(n, L, np.int64)
    for i in range(t - 1, -1, -1):
        f = freq[:, i]
        idx = np.flatnonzero(s >= ((L // M) << 16) * f)
        storage[idx, count[idx]] = s[idx] & 65535
        count[idx] += 1
        s[idx] >>= 16
        s = (s // f) * M + s % f + y[:, i] * (M - pr[:, i])
    # Three base bits and all excess upper shadows always charged.
    raw = np.stack((x >> 3, (x >> 1) & 1, x & 1), -1).astype(np.uint8).reshape(n, -1)
    shape = np.packbits(raw, axis=1)
    records = []
    bits = np.log2(M / freq).sum(1)
    for i in range(n):
        j = np.flatnonzero(extra[i])
        ex = np.column_stack((j, extra[i, j]))
        ensure((ex < 65536).all(), "escape")
        records.append(
            HEADER.pack(anchor[i], tick[i], t, len(j), count[i])
            + shape[i].tobytes()
            + ex.astype("<u2").tobytes()
            + storage[i, : count[i]].tobytes()
            + struct.pack("<Q", s[i])
        )
    raw_bytes = HEADER.size + (4 * t + 7) // 8 + 4 * np.count_nonzero(extra, axis=1)
    return records, bits, raw_bytes


def decode(records, data):
    w = load(data)
    n = len(records)
    header = np.array([HEADER.unpack_from(b) for b in records], dtype=np.int64)
    t = int(header[0, 2])
    ensure(
        1 <= t <= 512 and (header[:, 2] == t).all() and (header[:, 1] > 0).all(),
        "length",
    )
    a = (3 * t + 7) // 8
    shape = np.empty((n, a), np.uint8)
    extra = np.zeros((n, t), np.int64)
    digits = np.empty((n, t), np.int64)
    count = np.zeros(n, np.int64)
    s = np.empty(n, np.int64)
    for i, b in enumerate(records):
        k = int(header[i, 3])
        shape[i] = np.frombuffer(b, np.uint8, a, HEADER.size)
        ex = np.frombuffer(b, "<u2", 2 * k, HEADER.size + a).reshape(-1, 2)
        ensure((ex[:, 0] < t).all(), "exception index")
        extra[i, ex[:, 0]] = ex[:, 1]
        start = HEADER.size + a + 4 * k
        raw = np.frombuffer(b[start:-8], "<u2")
        ensure(len(raw) == header[i, 4] and len(raw) <= t, "word count")
        count[i] = len(raw)
        digits[i, : len(raw)] = raw
        s[i] = struct.unpack("<Q", b[-8:])[0]
    ensure(((s >= L) & (s < (L << 16))).all(), "state")
    r = np.unpackbits(shape, axis=1, count=3 * t).astype(np.int64).reshape(n, t, 3)
    x = 8 * r[:, :, 0] + 2 * r[:, :, 1] + r[:, :, 2]
    row = np.arange(n)
    counts = np.zeros((n, 16, 2), np.int64)
    for i in range(t):
        p = advance(counts, x[:, i - 1], w) if i else np.full(n, M // 2, np.int64)
        rem = s % M
        y = (rem >= M - p).astype(np.int64)
        f = np.where(y, p, M - p)
        s = (s // M) * f + rem - y * (M - p)
        idx = np.flatnonzero(s < L)
        count[idx] -= 1
        ensure((count[idx] >= 0).all(), "truncated")
        s[idx] = (s[idx] << 16) + digits[idx, count[idx]]
        if i:
            counts[row, x[:, i - 1], y] += 1
        x[:, i] += 4 * y
    ensure((s == L).all() and (count == 0).all(), "terminal")
    return compose(x, header[:, 0], header[:, 1], extra)
