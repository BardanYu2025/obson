"""A finite event state with no target, query time or market metadata inputs."""

from collections import deque

import numpy as np


def edges(length, phase, aligned=True):
    # phase is the end position modulo four in the uninterrupted segment.
    if not (1 <= length <= 512 and 0 <= phase < 4):
        raise ValueError("extent")
    tail = phase if aligned else length % 4
    left = (length - tail) % 4
    cut = np.r_[0, np.arange(left or 4, length, 4), length]
    if len(cut) > 129:
        cut = np.delete(cut, 1)
    assert np.diff(cut).min() >= 1 and np.diff(cut).max() <= 7 and len(cut) <= 129
    return cut


def events(x):
    return np.array(
        [x[:, 1].max(), x[:, 2].min(), x[:, 1].argmax(), x[:, 2].argmin()],
        dtype=np.int64,
    )


def pack(rows):
    # Per-window integer affine quantization. No absolute price scale in this state.
    level = rows[:, :, :2]
    low = level[:, :, 1].min(1, keepdims=True)
    size = np.maximum(level[:, :, 0].max(1, keepdims=True) - low, 1)
    code = ((level - low[:, :, None]) * 8191 + size[:, :, None] // 2) // size[
        :, :, None
    ]
    if code.max() > 8191 or code.min() < 0 or rows[:, :, 2:].max() > 6:
        raise ValueError("encoding")
    v = ((code << 3) | rows[:, :, 2:]).astype("<u2")
    return np.pad(v, ((0, 0), (0, 128 - v.shape[1]), (0, 0)))


def snapshot(x, phase, aligned=True):
    # x is B x available_history x OHLC ticks, never right-padded with observed bars.
    x = x[:, -512:]
    cut = edges(x.shape[1], phase, aligned)
    inds = cut[:-1, None] + np.arange(7)
    mask = inds >= cut[1:, None]
    y = x[:, np.minimum(inds, x.shape[1] - 1)]
    h = np.where(mask, -1, y[:, :, :, 1])
    low = np.where(mask, np.iinfo(np.int64).max, y[:, :, :, 2])
    return pack(np.stack((h.max(2), low.min(2), h.argmax(2), low.argmin(2)), 2))


class Ring:
    """Exact streaming witness. Only partial cells and their right neighbour need raw bars."""

    def __init__(self, offset=0):
        self.t = offset
        self.blocks = deque()
        self.n = 0

    def append(self, bar):
        if not self.blocks or self.t % 4 == 0:
            self.blocks.append(deque())
        self.blocks[-1].append(bar.copy())
        self.t += 1
        if self.n == 512:
            self.blocks[0].popleft()
            if not self.blocks[0]:
                self.blocks.popleft()
        else:
            self.n += 1
        groups = list(self.blocks)
        if len(groups) > 128:
            groups = [list(groups[0]) + list(groups[1])] + groups[2:]
        raw = np.stack([events(np.asarray(g)) for g in groups])
        return pack(raw[None])[0]


def decode(z, phase, lag, length=512, aligned=True):
    if z.shape[1:] != (128, 2) or z.dtype != np.uint16 or not 0 <= lag <= length - 64:
        raise ValueError("query")
    cut = edges(length, phase, aligned)
    x = z[:, : len(cut) - 1].astype("i8")
    pos = (x & 7) + cut[None, :-1, None]
    if np.any(pos >= cut[None, 1:, None]):
        raise ValueError("offset")
    pos -= length - 64 - lag
    h = np.full((len(x), 64), -1, dtype="i8")
    lo = np.full_like(h, (1 << 60))
    for f, series in enumerate((h, lo)):
        a = pos[:, :, f]
        i, j = np.nonzero((a >= 0) & (a < 64))
        series[i, a[i, j]] = x[i, j, f] >> 3
    return h, lo


def witness(h, lo):
    # Deepest H-before, L, H-after excursion. Peaks must occur on distinct bars.
    left = np.maximum.accumulate(h, axis=1)[:, :-2]
    right = np.maximum.accumulate(h[:, ::-1], axis=1)[:, ::-1][:, 2:]
    depth = np.minimum(left, right) - lo[:, 1:-1]
    depth = np.where(
        (left >= 0) & (right >= 0) & (lo[:, 1:-1] < (1 << 60)), depth, -(1 << 61)
    )
    j = depth.argmax(1) + 1
    i0 = np.arange(len(h))
    top1 = left[i0, j - 1]
    top2 = right[i0, j - 1]
    t = np.arange(h.shape[1])
    i = np.argmax((h == top1[:, None]) & (t < j[:, None]), 1)
    k = np.argmax((h == top2[:, None]) & (t > j[:, None]), 1)
    ok = (top1 >= 0) & (top2 >= 0) & (lo[i0, j] < (1 << 60))
    # Missing observations receive no credit.
    return (
        np.where(ok, np.sign(top1 - top2), 0),
        np.stack([i, j, k], 1),
        np.stack([top1, lo[i0, j], top2], 1),
    )


def direct(x, lag, mode):
    h = x[:, :, 1]
    low = x[:, :, 2]
    if mode == "close":
        h = low = x[:, :, 3]
    if mode == "pair":
        h = h.reshape(len(x), 256, 2).max(2).repeat(2, axis=1)
        low = low.reshape(len(x), 256, 2).min(2).repeat(2, axis=1)
    bins = 15 if mode == "nibbles" else 255
    floor = low.min(1, keepdims=True)
    den = np.maximum(h.max(1, keepdims=True) - floor, 1)

    def scale(y):
        return ((y - floor) * bins + den // 2) // den

    a, b = scale(h), scale(low)
    sl = slice(448 - lag, 512 - lag)
    if mode == "pair":
        # Exactly two bytes per pair. Place both extrema on the first bar of the pair.
        a[:, 1::2] = -1
        b[:, 1::2] = 1 << 60
    return a[:, sl], b[:, sl]


def raw_target(x):
    h, lo = x[:, :, 1], x[:, :, 2]
    sign, time, values = witness(h, lo)
    span = h.max(1) - lo.min(1)
    first, bottom, second = values.T
    ceiling = np.minimum(first, second)
    shape = (span > 0) & (np.diff(time, axis=1).min(1) >= 3)
    shape &= (ceiling - bottom) * 10 >= 4 * span
    shape &= (ceiling - np.maximum(x[:, 0, 3], x[:, -1, 3])) * 20 >= span
    gap = np.abs(first - second)
    clear = shape & (25 * gap >= span)
    robust = (
        (span > 0)
        & (np.diff(time, axis=1).min(1) >= 4)
        & (100 * (ceiling - bottom) >= 45 * span)
    )
    robust &= (100 * (ceiling - np.maximum(x[:, 0, 3], x[:, -1, 3])) >= 8 * span) & (
        100 * gap >= 6 * span
    )
    return sign, time, clear, robust
