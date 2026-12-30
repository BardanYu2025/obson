"""Retrospective comparisons of prices inside each eight-bar block, excluding both endpoints."""

import numpy as np
from .address import quotes

NAMES = (
    "order",
    "order8",
    "order32",
    "order128",
    "extrema",
    "drawdown",
    "crossings",
    "turns",
)


def features(x):
    assert x.shape[1:] == (512, 4) and (x > 0).all() and x.dtype.kind == "i"
    r = x.reshape(len(x), 64, 8, 4)[:, :, 1:7]
    h, low_path, c = (r[:, :, :, i] for i in (1, 2, 3))
    # All occurrences of one extreme must precede the other, else abstain.
    before = 5 - h[:, :, ::-1].argmax(2) < low_path.argmin(2)
    after = 5 - low_path[:, :, ::-1].argmin(2) < h.argmax(2)
    order = before.astype("f8") - after
    high, low = c.max(2), c.min(2)
    size = high - low
    drop = (np.maximum.accumulate(c, axis=2) - c).max(2)
    draw = drop / np.maximum(size, 1)
    side = np.sign(2 * c - high[:, :, None] - low[:, :, None])
    # A touch on the middle line holds the previous side, leading touches stay neutral.
    i = np.maximum.accumulate(np.where(side != 0, np.arange(6), 0), axis=2)
    active = np.take_along_axis(side, i, axis=2)
    crosses = (active[:, :, 1:] * active[:, :, :-1] < 0).sum(2) / 5
    s = np.sign(np.diff(c, axis=2))
    turns = np.where(s[:, :, :-1] * s[:, :, 1:] < 0, s[:, :, :-1], 0)
    return np.concatenate(
        [
            order[:, :, None],
            (2 * draw - 1)[:, :, None],
            (2 * crosses - 1)[:, :, None],
            turns,
        ],
        axis=2,
    )


def prepare(tape, idx, parts):
    # All descriptors are centered *within the window*. Permute intact segments.
    f = np.concatenate(
        [
            features(quotes(tape, idx.offsets[i : i + 256]))
            for i in range(0, len(idx.offsets), 256)
        ]
    )
    f -= f.mean(axis=1, keepdims=True)
    f /= np.sqrt(128)
    return [
        *parts,
        *(f[:, :, i] for i in range(3)),
        f[:, :, 3:].reshape(len(f), -1) / 2,
    ]


def measure(values, q, picked):
    assert picked.shape[0] == len(q) and picked.ndim == 2 and len(values) == 7
    out = np.empty((*picked.shape, len(NAMES)), dtype="f8")
    for i in range(0, len(q), 256):
        s = slice(i, i + 256)
        for j, v in enumerate(values, 1):
            out[s, :, j] = np.einsum("ij,ikj->ik", v[q[s]], v[picked[s]])
    out[:, :, 0] = out[:, :, 1:4].mean(2)
    assert np.isfinite(out).all() and np.max(np.abs(out)) <= 0.5000001
    return out


def selections(top, cos, sims):
    # One pair per query chosen solely by closeness of the baseline scores.
    # Among five sorted values the smallest difference occurs at adjacent ranks.
    j = (cos[:, :-1] - cos[:, 1:]).argmin(1)
    near = np.column_stack((j, j + 1))
    r = np.arange(len(j))
    pair = top[r[:, None], near]
    picks = {}
    for method, y in sims.items():
        assert y.shape == top.shape and np.isfinite(y).all()
        pos = np.lexsort((top, -y), axis=1)[:, 0]
        side = np.lexsort((pair, -y[r[:, None], near]), axis=1)[:, 0]
        picks[method] = np.column_stack([top[r, pos], pair[r, side]])
    return picks, near, cos[r, j] - cos[r, j + 1]
