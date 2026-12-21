"""Sealed natural questions and counterfactual addresses. No scores used for eligibility."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows


def role(prior, high, close):
    # above, intrabar-only crossing, untouched (including a tie)
    return (close <= prior).astype("i1") + (high <= prior).astype("i1")


def roll(a, width):
    return windows(a, width, axis=-1)[..., 512 - width :, :]


def question_rows(g):
    # p,delta,side,bar,field in chronological order, exactly 512 for each endpoint
    o, h, lw, c = np.moveaxis(g, -1, 0)
    prior_h = windows(h, 32, axis=-1)[..., 479:-1, :]
    prior_l = windows(lw, 32, axis=-1)[..., 479:-1, :]
    above = prior_h.max(-1)
    below = prior_l.min(-1)
    new = c[..., 511:]
    high = h[..., 511:]
    low = lw[..., 511:]
    prev = c[..., 510:-1]
    y = role(above, high, new)
    z = role(-below, -low, -new)
    older = windows(abs(np.diff(c, axis=-1)), 32, axis=-1)
    avg = older[..., 478:-1, :].mean(-1)
    quiet = (avg < older[..., 446:-33, :].mean(-1)) & (abs(new - prev) > avg)
    high_time = roll(h, 512).argmax(-1)
    low_time = roll(lw, 512).argmin(-1)
    direction = np.sign(new - o[..., :224])
    order = np.sign(low_time - high_time)
    # Split the high by support: one bar whose wick alone establishes it, or other.
    peak_index = prior_h.argmax(-1)
    solo = ((prior_h == above[..., None]).sum(-1) == 1) & (
        above
        > np.maximum(
            np.take_along_axis(o, peak_index + np.arange(479, 703), axis=2),
            np.take_along_axis(c, peak_index + np.arange(479, 703), axis=2),
        )
    )

    def crossed(level, end, cls):
        a = role(level - prev, (end - prev)[:, ::-1], (cls - prev)[:, ::-1])
        natural = role(level, end, cls)
        mask = ((natural == 1) != (a == 1)).all(1) & (
            (natural[:, 0] == 1) == (natural[:, 1] == 1)
        )
        return np.where(mask, np.where(natural[:, 0] == 1, 1, -1), 0)

    up = crossed(above, high, new)
    # Inverted coordinate has previous close -prev.
    down = crossed(2 * prev - below, 2 * prev - low, 2 * prev - new)
    spread = roll(h, 512).max(-1) - roll(lw, 512).min(-1)
    repeated = (prior_h == above[..., None]).sum(-1) > 1
    return np.stack(
        [y, z, direction, order, quiet, solo, spread, repeated], -1
    ).transpose(0, 2, 1, 3), np.stack([up, down], -1)


class Questions:
    def __init__(self, p):
        xs, qs = zip(*(question_rows(p.grid[i : i + 24]) for i in range(0, len(p), 24)))
        a = np.concatenate(xs)
        self.cross = np.concatenate(qs).astype("i1")
        self.y = a[..., :2].astype("i1")
        self.dir = a[..., 2].astype("i1")
        self.order = a[..., 3].astype("i1")
        self.quiet = a[..., 4].astype(bool)
        self.solo = a[..., 5].astype(bool)
        self.spread = a[..., 6].astype("i4")
        self.repeated = a[..., 7].astype(bool)
        self.p = p

    def labels(self):
        return dict(
            upper=self.y[..., 0],
            lower=self.y[..., 1],
            direction=np.sign(self.dir),
            order=np.sign(self.order),
        )


def support(p, sel):
    keep = sel.reshape(len(p), -1).any(1)
    blocks, n = np.unique(p.block[keep], return_counts=True)
    return dict(
        pairs=int(keep.sum()),
        products=len(np.unique(p.product[keep])),
        blocks=len(blocks),
        effective=round(float(n.sum() ** 2 / (n @ n)), 4) if len(n) else 0.0,
        items=int(sel.sum()),
    )


def coverage(t):
    p = t.p
    a = dict(
        all=support(p, np.ones(len(p), bool)),
        cross=support(p, t.cross != 0),
        quiet=support(p, t.quiet & np.any(t.y == 0, axis=-1)),
        single_wick=support(p, t.solo),
        order=support(p, t.order != 0),
        direction=support(p, t.dir != 0),
    )
    for i in range(2):
        for j in range(3):
            a[f"side{i}_class{j}"] = support(p, t.y[..., i] == j)
    return a


def qualified(s):
    return (
        s["pairs"] >= 2000
        and s["products"] >= 30
        and s["blocks"] >= 20
        and s["effective"] >= 16
    )


def find_wicks(p, far, limit, lower=False):
    # Mirror prices only for selecting lower-wick questions. Require a change in
    # role if only the unique wick is removed. Use the entire past in the far case.
    out = []
    for ix in range(0, len(p), 24):
        g = p.grid[ix : ix + 24]
        if lower:
            g = -g[..., [0, 2, 1, 3]]
        h = g[..., 1]
        k = 511 if far else 32
        hist = windows(h, k, axis=-1)[..., 511 - k : -1, :]
        top = hist.max(-1)
        at = hist.argmax(-1)
        lag = k - at
        idx = np.arange(224) + 511 - lag
        body = np.take_along_axis(np.maximum(g[..., 0], g[..., 3]), idx, axis=2)
        other = np.where(hist == top[..., None], -(2**45), hist).max(-1)
        alt = np.maximum(body, other)
        end = h[..., 511:]
        close = g[..., 511:, 3]
        a = role(top, end, close)
        b = role(alt, end, close)
        good = ((hist == top[..., None]).sum(-1) == 1) & (a != b) & (top > body)
        if far:
            good &= lag > 32
        i, j = np.where(good.any(-1))
        at_end = good[i, j].argmax(-1)
        for r, s, t in zip(i, j, at_end):
            out.append([ix + r, t, s, 511 - lag[r, s, t], a[r, s, t], b[r, s, t]])
    arr = np.asarray(out, "i8").reshape(-1, 6)
    if not len(arr):
        raise ValueError("no isolated wick counterfactuals")
    return arr[np.random.default_rng(900 + int(far)).permutation(len(arr))[:limit]]


WICK_GROUPS = (
    ("near", False, False),
    ("far", True, False),
    ("near_low", False, True),
    ("far_low", True, True),
)
