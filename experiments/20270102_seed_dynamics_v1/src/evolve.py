"""Finite integer initial condition. Every bar is reconstructed from decoded state only."""

from typing import NamedTuple
import struct
import numpy as np
from base import ensure

M = 4096
L = 1 << 30
WORD = 65536
MASK = WORD - 1
K = 16
TOP = K - 1
ROOT = K**3 + K
HEAD = struct.Struct("<HHQQ")
MODES = ("plain", "activity", "last", "bag", "separate", "ordered")
LAGS = {"near": (2, 3), "far": (17, 33)}


class Tape(NamedTuple):
    opening: np.ndarray
    reset: np.ndarray
    symbols: np.ndarray
    raw: np.ndarray


def arms():
    return ["plain", "activity", "last"] + [
        k + "_" + m for k in LAGS for m in MODES[3:]
    ]


def split(arm):
    return arm.split("_") if "_" in arm else ("near", arm)


def zig(a):
    return np.abs(a) * 2 - (a < 0)


def unzig(a):
    return (a >> 1) ^ -(a & 1)


def prepare(x, t):
    n, w = x.shape[:2]
    ensure(
        x.dtype == np.int64
        and x.shape == (n, w, 4)
        and t.shape == (n, w)
        and 0 < w <= 512
        and n > 0,
        "input",
    )
    ensure(
        x.min() > 0 and x.max() < 2**60 and (np.diff(t, axis=1) > 0).all(), "price/time"
    )
    o, h, lo, c = x.transpose(2, 0, 1)
    gap = o - np.column_stack([o[:, 0], c[:, :-1]])
    raw = np.stack(
        [zig(gap), zig(c - o), h - np.maximum(o, c), np.minimum(o, c) - lo], -1
    )
    ensure((raw >= 0).all(), "OHLC")
    diff = raw.copy()
    diff[:, :, :2] = np.abs(unzig(raw[:, :, :2]))
    current = np.gcd.accumulate(np.gcd.reduce(diff, axis=-1), axis=1)
    scale = np.maximum(
        1, np.column_stack((np.zeros(n, dtype=np.int64), current[:, :-1]))
    )[:, :, None]
    tokens = np.where(diff % scale == 0, diff // scale, TOP)
    tokens[:, :, :2] = 2 * tokens[:, :, :2] - (raw[:, :, :2] & 1)
    reset = np.column_stack([np.ones(n, bool), np.diff(t, axis=1) != 1])
    return Tape(o[:, 0], reset, np.minimum(tokens, TOP).astype(np.uint8), raw)


def ages(reset):
    i = np.arange(reset.shape[1])
    return i - np.maximum.accumulate(np.where(reset, i, 0), axis=1)


def history(tape, lag):
    age = ages(tape.reset)
    s = tape.symbols
    n, w, _ = s.shape
    b, c = LAGS[lag]
    out = np.zeros((4, 1 + K + K**3, K), np.int64)
    # Use every row for the marginal; shorter contexts have their own counts.
    for k in range(4):
        y = s[:, :, k].astype(np.int64)
        out[k, ROOT] = np.bincount(y.ravel(), minlength=K)
        idx = np.nonzero(age >= 1)
        i, j = idx
        out[k, K**3 : ROOT] = np.bincount(
            y[i, j - 1] * K + y[idx], minlength=K**2
        ).reshape(K, K)
        i, j = np.nonzero(age >= c)
        z = ((y[i, j - 1] * K + y[i, j - b]) * K + y[i, j - c]) * K + y[i, j]
        out[k, : K**3] = np.bincount(z, minlength=K**4).reshape(-1, K)
    return out


def table(counts, mode):
    ensure(mode in MODES, "mode")

    def prob(a):
        return a / a.sum(-1, keepdims=True)

    p0 = prob(counts[:, ROOT].astype(float) + 1)
    p1 = prob(counts[:, K**3 : ROOT] + K * p0[:, None])
    if mode == "activity":
        # Equal absolute signed moves share a row. Magnitude-only fields stay unchanged.
        one = counts[:2, K**3 : ROOT] + K * p0[:2, None]
        partner = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15])
        p1[:2] = prob(one + one[:, partner])
    h = counts[:, : K**3].reshape(4, K, K, K, K)
    prior = p1[:, :, None, None, :] * K
    joint = prob(h + prior)
    if mode == "bag":
        joint = prob(h + h.swapaxes(2, 3) + 2 * prior)
    if mode == "separate":
        left = prob(h.sum(3, keepdims=True) + prior)
        right = prob(h.sum(2, keepdims=True) + prior)
        joint = prob(left * right / prior)
    p = np.concatenate((joint.reshape(4, -1, K), p1, p0[:, None]), axis=1)
    # One count per symbol, remaining counts assigned by rounded cumulative sum.
    end = np.rint(p.cumsum(-1) * (M - K)).astype(np.int64) + np.arange(1, K + 1)
    cdf = np.concatenate((np.zeros_like(end[:, :, :1]), end), -1)
    ensure((cdf[:, :, -1] == M).all() and (np.diff(cdf, axis=2) > 0).all(), "frequency")
    return cdf.astype(np.uint16)


def address(y, age, t, arm):
    lag, mode = split(arm)
    n = len(y)
    if t == 0 or mode == "plain":
        return np.full((n, 4), ROOT, dtype=np.int32)
    a = y[:, t - 1].astype(np.int32)
    z = np.where(age[:, None] > 0, K**3 + a, ROOT)
    b, c = LAGS[lag]
    if t >= c and mode not in ("last", "activity"):
        ab = (a * K + y[:, t - b]) * K + y[:, t - c]
        z = np.where(age[:, None] >= c, ab, z)
    return z


class Words:
    def __init__(self, n):
        self.count = np.zeros(n, dtype=np.int64)
        self.buffer = np.empty((n, 256), np.uint16)

    def push(self, idx, val):
        if len(idx) == 0:
            return
        pos = self.count[idx]
        if pos.max() >= self.buffer.shape[1]:
            self.buffer = np.concatenate([self.buffer, np.empty_like(self.buffer)], 1)
        self.buffer[idx, pos] = val
        self.count[idx] += 1

    def pop(self, idx):
        self.count[idx] -= 1
        ensure((self.count[idx] >= 0).all(), "exhausted")
        return self.buffer[idx, self.count[idx]].astype(np.int64)


def spill(pool, idx, values):
    big = idx[values[idx] >= MASK]
    if len(big):
        for k in (3, 2, 1, 0):
            pool.push(big, (values[big] >> (16 * k)) & MASK)
    pool.push(idx, np.minimum(values[idx], MASK))


def read_spill(pool, idx):
    val = pool.pop(idx)
    big = val == MASK
    if big.any():
        val[big] = 0
        for k in range(4):
            val[big] += pool.pop(idx[big]) << (16 * k)
    return val


def compress(tape, book, arm):
    _, reset, y, raw = tape
    n, w, _ = y.shape
    age = ages(reset)
    pool = Words(n)
    state = np.full(n, L, dtype=np.int64)
    row = np.arange(n)
    for t in range(w - 1, -1, -1):
        addr = address(y, age[:, t], t, arm)
        for k in range(3, -1, -1):
            s = y[:, t, k]
            idx = np.flatnonzero(s == TOP)
            if len(idx):
                spill(pool, idx, raw[:, t, k])
            a = book[k, addr[:, k], s].astype(np.int64)
            f = book[k, addr[:, k], s + 1] - a
            idx = row[state >= (L // M) * WORD * f]
            pool.push(idx, state[idx] & MASK)
            state[idx] >>= 16
            state = (state // f) * M + (state % f) + a
    ensure(((state >= L) & (state < L * WORD)).all(), "head range")
    mask = np.packbits(reset, axis=1)
    return [
        HEAD.pack(w, m, o, i) + a.tobytes() + b[:m].astype("<u2", copy=False).tobytes()
        for m, o, i, a, b in zip(
            pool.count, tape.opening, state, mask, pool.buffer, strict=True
        )
    ]


def expand(records, book, arm):
    # Deliberately no input tape, price grid, symbol cache, or teacher observations.
    n = len(records)
    header = np.array([HEAD.unpack_from(r) for r in records], dtype=np.int64)
    w = int(header[0, 0])
    ensure((header[:, 0] == w).all() and 1 <= w <= 512, "length")
    size = (w + 7) // 8
    pool = Words(n)
    pool.count = header[:, 1].copy()
    pool.buffer = np.empty((n, pool.count.max()), np.uint16)
    resets = np.empty((n, size), np.uint8)
    for j, r in enumerate(records):
        start = HEAD.size + size
        ensure(len(r) == start + pool.count[j] * 2, "frame")
        resets[j] = np.frombuffer(r, np.uint8, size, HEAD.size)
        pool.buffer[j, : pool.count[j]] = np.frombuffer(r, "<u2", pool.count[j], start)
    ensure(((header[:, 3] >= L) & (header[:, 3] < L * WORD)).all(), "initial range")
    reset = np.unpackbits(resets, axis=1, count=w)
    ensure(reset[:, 0].all(), "reset")
    prev = header[:, 2].copy()
    state = header[:, 3].copy()
    y = np.zeros((n, w, 4), np.uint8)
    x = np.empty((n, w, 4), np.int64)
    scale = np.zeros(n, np.int64)
    age = np.zeros(n, np.int64)
    for t in range(w):
        age = np.where(reset[:, t] != 0, 0, age + 1)
        addr = address(y, age, t, arm)
        delta = np.empty((n, 4), np.int64)
        step = np.maximum(1, scale)
        for k in range(4):
            cdf = book[k, addr[:, k]]
            rem = state % M
            s = np.zeros(n, np.int64)
            rows = np.arange(n)
            for bit in (8, 4, 2, 1):
                s += (cdf[rows, s + bit] <= rem) * bit
            y[:, t, k] = s
            a = cdf[rows, s].astype(np.int64)
            f = cdf[rows, s + 1] - a
            state = (state // M) * f + rem - a
            idx = np.flatnonzero(state < L)
            if len(idx):
                state[idx] = (state[idx] << 16) + pool.pop(idx)
            delta[:, k] = (unzig(s) if k < 2 else s) * step
            idx = np.flatnonzero(s == TOP)
            if len(idx):
                u = read_spill(pool, idx)
                delta[idx, k] = unzig(u) if k < 2 else u
        scale = np.gcd(scale, np.gcd.reduce(np.abs(delta), axis=1))
        gap, b, upper, lower = delta.T
        o = prev + gap
        prev = o + b
        x[:, t, 0] = o
        x[:, t, 1] = np.maximum(o, prev) + upper
        x[:, t, 2] = np.minimum(o, prev) - lower
        x[:, t, 3] = prev
    ensure((pool.count == 0).all() and (state == L).all(), "terminal state")
    return x
