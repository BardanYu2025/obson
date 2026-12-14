"""Held-out question families. Never used to sample, label or calibrate pretraining."""

import hashlib

import numpy as np

from .topics import disjoint


def labels(x):
    """Absolute chronological order. End-of-window normalization for retrospective descriptions only."""
    price = np.log(x.astype("f8"))
    hi = price[:, :, 1].max(1)
    lo = price[:, :, 2].min(1)
    span = hi - lo
    z = (price - lo[:, None, None]) / np.where(span > 0, span, 1)[:, None, None]
    o, h, low, c = z.round(10).transpose(2, 0, 1)
    up = h >= 2 / 3
    down = low <= 1 / 3
    row = np.arange(len(x))
    index = (up | down).argmax(1)
    side = up[row, index].astype("i8")
    valid = (span > 0) & (index <= 55) & ~(up & down)[row, index]
    valid &= (np.minimum(o, c)[row, index] > 1 / 3) & (
        np.maximum(o, c)[row, index] < 2 / 3
    )
    same = np.where(side[:, None] > 0, c >= 2 / 3, c <= 1 / 3)
    later = same[row[:, None], np.minimum(63, index[:, None] + np.arange(1, 9))]
    run = (later[:, 2:] & later[:, 1:-1] & later[:, :-2]).any(1)
    # Independent repetition test. Count changes of side, ignoring the middle third.
    sign = up.astype("i8") - down.astype("i8")
    last = np.maximum.accumulate(np.where(sign != 0, np.arange(1, 65), 0), 1)
    seq = np.take_along_axis(np.pad(sign, ((0, 0), (1, 0))), last, 1)
    switches = ((seq[:, 1:] * seq[:, :-1]) < 0).sum(1)
    known = (span > 0) & ~(up & down).any(1) & (switches > 0)
    return dict(
        acceptance=np.where(valid, run, -1),
        repeat=np.where(known, switches >= 2, -1),
        first=side,
        activity=(h - low).sum(1),
        net=c[:, -1] - o[:, 0],
        touch=index,
    )


def panel(m, split):
    rows = disjoint(m, split, 1)
    stamps = np.stack([m.get(k, 512)["time"][[0, -1]] for k in rows])
    products = np.asarray([m.runs[i][0] for i, j in rows])
    x = np.stack([m.get(k, 512)["value"][-64:, :4] for k in rows])
    return dict(
        **labels(x),
        addr=np.asarray(rows),
        start=stamps[:, 0],
        end=stamps[:, 1],
        block=stamps[:, 1] // 40320,
        product=products,
        ohlc=x,
    )


def coverage(p):
    out = {}
    for key in ("acceptance", "repeat"):
        y = p[key]
        out[key] = dict(
            classes=[int((y == c).sum()) for c in (0, 1)],
            blocks=[len(np.unique(p["block"][y == c])) for c in (0, 1)],
        )
    h = hashlib.sha256()
    for key in ("addr", "start", "end", "acceptance", "repeat", "first", "touch"):
        h.update(p[key].astype("<i8").tobytes())
    return dict(sha256=h.hexdigest(), windows=len(p["addr"]), **out)
