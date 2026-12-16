"""Same 512-byte extremum/time comparator as in the rolling screen."""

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
