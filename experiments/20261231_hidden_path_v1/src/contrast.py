"""Twin comparisons on observed bars. Only coarse fields may affect allocation."""

import numpy as np
from base import ensure

PERIODS = (5, 15)
BLOCK = 28 * 1440


def order(rows):
    top = rows[:, :, 1] == rows[:, :, 1].max(1, keepdims=True)
    low = rows[:, :, 2] == rows[:, :, 2].min(1, keepdims=True)
    first_top = top.argmax(1)
    first_low = low.argmax(1)
    last_top = rows.shape[1] - 1 - top[:, ::-1].argmax(1)
    last_low = rows.shape[1] - 1 - low[:, ::-1].argmax(1)
    return (last_top < first_low).astype(int) - (last_low < first_top).astype(int)


def complex_history(h):
    high = h[:, :, 1].max(1)
    low = h[:, :, 2].min(1)
    sides = np.sign(2 * h[:, :, 3] - high[:, None] - low[:, None])
    last = np.zeros(len(h))
    moves = np.zeros(len(h), int)
    for sign in sides.T:
        moves += last * sign < 0
        last = np.where(sign == 0, last, sign)
    return (4 * abs(h[:, -1, 3] - h[:, 0, 0]) <= high - low) & (moves >= 4)


def twins(q, t, parent, hard, k, flow):
    """One contract and partition at a time. Match distinct nonoverlapping parents."""
    cur = q[:, -1]
    a, b, c, d = cur.T
    clock = t[:, -1] % 1440
    session = np.searchsorted([6 * 60, 12 * 60, 18 * 60], clock, side="right")
    block = t[:, -1] // BLOCK
    ok = (b > c) & (t[:, -1] - t[:, -2] == k) & (t[:, 0] // BLOCK == block)
    flow["possible"] += len(t)
    flow["eligible"] += int(ok.sum())
    key = np.stack([block, session, b - a, c - a, d - a, a - q[:, -2, 3], hard], axis=1)
    live = np.flatnonzero(ok)
    if not len(live):
        return np.empty((0, 2), int)
    # Sort by key, then first opening, then clock. Split by independent parent.
    at = live[np.lexsort((t[live, -1], a[live], *key[live].T[::-1]))]
    start = np.r_[True, (key[at][1:] != key[at][:-1]).any(1)]
    uid = start.cumsum() - 1
    selected = []
    for side in (0, 1):
        ix = np.flatnonzero((parent[at] % 2) == side)
        groups = uid[ix]
        rank = np.arange(len(ix))
        within = rank - np.maximum.accumulate(
            np.where(np.r_[True, np.diff(groups) != 0][: len(ix)], rank, 0)
        )
        selected.append((ix, groups * (len(t) + 1) + within))
    _, x, y = np.intersect1d(
        selected[0][1], selected[1][1], assume_unique=True, return_indices=True
    )
    i = at[selected[0][0][x]]
    j = at[selected[1][0][y]]
    ensure(np.all(key[i] == key[j]) and np.all(parent[i] != parent[j]), "pair")
    ensure(len(np.unique(np.r_[i, j])) == 2 * len(i), "duplicate")
    flow["pairs"] += len(i)
    return np.column_stack([i, j])


def features(q, t, r):
    # 17 earlier bars. Bar zero supplies only the close before the 16-bar history.
    h = q[:, 1:-1, :].astype(float)
    op, hi, lo, cl = h.transpose(2, 0, 1)
    gap = op - q[:, :-2, 3]
    spread = hi - lo
    scale = (spread + abs(gap)).mean(1)
    anchor = q[:, -1, 0].astype(float)
    width = q[:, -1, 1] - q[:, -1, 2]
    unit = np.where(scale > 0, scale, width)
    elem = np.arcsinh(
        np.stack([cl - op, spread, hi + lo - cl - op, gap], -1) / unit[:, None, None]
    )
    old = elem[:, :14]
    clock = t[:, -1] % 1440
    recent = np.column_stack(
        [
            np.log(anchor),
            np.log(unit),
            clock / 1440,
            np.sin(2 * np.pi * clock / 1440),
            np.cos(2 * np.pi * clock / 1440),
            np.log1p(t[:, -2] - t[:, -3]),
            elem[:, 14:].reshape(len(q), -1),
        ]
    )
    # The conditioning baseline intentionally includes scale, the last two bars,
    # marginal moments and total return of the earlier history.
    bag = np.column_stack(
        [
            old.mean(1),
            old.std(1),
            np.abs(old).mean(1),
            (old[:, :, 0] > 0).mean(1),
            np.arcsinh((cl[:, 13] - q[:, 0, 3]) / unit),
            np.log1p((np.diff(t[:, :15], axis=1)).max(1)),
        ]
    )
    # A crude two-half split controls for broad trend without minute labels.
    coarse = old[:, :7].mean(1) - old[:, 7:].mean(1)

    def contrast(a):
        return (a - a.mean(1, keepdims=True))[:, :-1].reshape(len(a), -1)

    shuffle = r.random(old.shape[:2]).argsort(1)
    # Current offsets and gap are exactly shared by both sides of a comparison.
    cond = np.column_stack(
        [(q[:, -1, 3] - anchor) / width, (anchor - q[:, -1, 2]) / width - 0.5]
    )

    def interaction(z):
        return np.concatenate([z, z * cond[:, 0, None], z * cond[:, 1, None]], axis=1)

    return {
        name: interaction(a)
        for name, a in dict(
            recent=recent,
            bag=bag,
            coarse=coarse,
            ordered=contrast(old),
            permuted=contrast(np.take_along_axis(old, shuffle[:, :, None], axis=1)),
        ).items()
    }


def outcomes(q, fine):
    # Sealed target fields. Last close is already known.
    low = q[:, -1, 2]
    width = q[:, -1, 1] - low
    within = (fine[:, :-1, 3] - low[:, None]) / width[:, None]
    return dict(
        path=within,
        activity=np.abs(np.diff(np.column_stack([q[:, -1, 0], fine[:, :, 3]]), axis=1))
        / width[:, None],
        sequence=order(fine)[:, None],
    )


def panel(rows, k, flow):
    p, c = rows[0][1:3]
    j = 6 if k == 5 else 7
    T = 480 // k
    n = T - 17
    base = np.arange(n)[None, :, None] + np.arange(18)
    q = np.stack([row[j] for row in rows])[:, base[0]].reshape(-1, 18, 4)
    clocks = np.stack([row[4][::k] for row in rows])[:, base[0]].reshape(-1, 18)
    fine = (
        np.stack([row[5] for row in rows])
        .reshape(-1, T, k, 4)[:, 17:]
        .reshape(-1, k, 4)
    )
    parent = np.arange(len(rows)).repeat(n)
    hard = complex_history(q[:, 1:-1])
    pairs = twins(q, clocks, parent, hard, k, flow)
    if not len(pairs):
        return
    idx = pairs.ravel()
    x = q[idx]
    t = clocks[idx]
    y = fine[idx]
    ensure(
        np.array_equal(y[:, 0, 0], x[:, -1, 0])
        and np.array_equal(y[:, -1, 3], x[:, -1, 3]),
        "ends",
    )
    # one fixed stream by tape address and period; permutations independent of targets
    feat = features(x, t, np.random.default_rng([rows[0][3], k, 655]))
    labels = outcomes(x, y)

    def difference(v):
        return (v[::2] - v[1::2]).astype("float32")

    fields = {name: difference(v) for name, v in {**feat, **labels}.items()}
    fields.update(
        block=t[::2, -1] // BLOCK,
        hard=hard[idx[::2]],
        product=np.full(len(pairs), p, dtype="U4"),
        address=t[:, -1].reshape(-1, 2),
        opening_offset=(x[:, -1, 0] - x[:, -1, 2]).reshape(-1, 2),
        width=(x[:, -1, 1] - x[:, -1, 2]).reshape(-1, 2),
        relative_close=(y[:, :, 3] - x[:, -1, 2, None]).reshape(-1, 2, k),
        first=labels["sequence"].reshape(-1, 2),
    )
    return fields
