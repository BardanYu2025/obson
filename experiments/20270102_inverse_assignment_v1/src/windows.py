"""Admissible historical tapes. Never loads a network."""

import numpy as np
from base import ensure, digest
from frames import CUT, forbidden, parent_runs

COUNTS = {"later": 9901, "other": 2159}


def collect(tape, pack):
    a, groups, held = parent_runs(tape)
    intervals = forbidden(pack)
    panels = {key: [] for key in ("early", "later", "other")}
    for (p, c), by in sorted(groups.items()):
        for start, end in by[1]:
            for i in range(start, end - 511, 512):
                u = a[i : i + 512]
                left, right = u[0, 0], u[-1, 0]
                if any(left < r and right >= low for low, r in intervals[c]):
                    continue
                if left >= CUT:
                    key = "other" if p in held else "later"
                elif right < CUT and p not in held:
                    key = "early"
                else:
                    continue
                o, h, low, cl = u[:, 1:].T
                ensure(
                    (np.diff(u[:, 0]) > 0).all()
                    and (low > 0).all()
                    and (np.maximum(o, cl) <= h).all()
                    and (np.minimum(o, cl) >= low).all(),
                    "physical bars",
                )
                panels[key].append((p, c, i, u))
    for k, n in COUNTS.items():
        ensure(len(panels[k]) == n, k)
    return panels


SPAN = 28 * 1440


def grid(q, w):
    """Fixed wall grid for two consecutive bars. Drop incomplete or split rows."""
    t = q[:, 0]
    i = np.flatnonzero(t % (2 * w) == 0)
    i = i[i + 2 * w <= len(t)]
    j = i + 2 * w - 1
    keep = (
        ((t[j] - t[i]) == 2 * w - 1)
        & (t[i] // SPAN == t[j] // SPAN)
        & (t[i] // SPAN != CUT // SPAN)
    )
    return i[keep]


def visible(v):
    """All and only matching keys from prices. v[n,2,w,4]."""
    x, y = v[:, 0], v[:, 1]
    o = y[:, 0, 0]
    return np.stack(
        (
            y[:, :, 1].max(1) - o,
            o - y[:, :, 2].min(1),
            y[:, -1, 3] - o,
            o - x[:, -1, 3],
        ),
        axis=1,
    )


def matched(rows, w, seed=249):
    ids = {p: i for i, p in enumerate(sorted({r[0] for r in rows}))}
    contracts = {p: i for i, p in enumerate(sorted({(r[0], r[1]) for r in rows}))}
    keys, addr = [], []
    for row, (prod, c, loc, q) in enumerate(rows):
        i = grid(q, w)
        if not len(i):
            continue
        t = q[i + w, 0]
        u = q[i[:, None] + np.arange(2 * w), 1:].reshape(-1, 2, w, 4)
        keys.append(
            np.column_stack(
                (
                    np.full(len(i), ids[prod]),
                    np.full(len(i), contracts[prod, c]),
                    t // SPAN,
                    t % 1440,
                    visible(u),
                )
            )
        )
        addr.append(np.column_stack((np.full(len(i), row), i, loc + i, t)))
    k = np.concatenate(keys)
    a = np.concatenate(addr)
    ensure(np.all(np.diff(np.sort(a[:, 2])) >= 2 * w), "reuse")
    # No comparison within the same parent. Each parent contributes to one block only.
    least = np.full(len(rows), np.iinfo(np.int64).max, dtype=np.int64)
    most = np.full(len(rows), -1, dtype=np.int64)
    np.minimum.at(least, a[:, 0], k[:, 2])
    np.maximum.at(most, a[:, 0], k[:, 2])
    valid = (least == most)[a[:, 0]]
    timed = len(a)
    k, a = k[valid], a[valid]
    rng = np.random.default_rng(seed)
    _, g = np.unique(k, axis=0, return_inverse=True)
    ix = np.lexsort((rng.random(len(g)), g))
    counts = np.bincount(g)
    start = np.cumsum(counts) - counts
    # Initially pair inside each visible stratum. Discard a pair if it violates the time/parent guard.
    first = np.repeat(start, counts // 2) + 2 * (
        np.arange((counts // 2).sum())
        - np.repeat(np.cumsum(counts // 2) - counts // 2, counts // 2)
    )
    lft, rgt = ix[first], ix[first + 1]
    ok = (a[lft, 0] != a[rgt, 0]) & (abs(a[lft, 3] - a[rgt, 3]) >= 1440)
    take = np.column_stack((lft[ok], rgt[ok]))
    ensure(len(take) > 0 and np.unique(take).size == take.size, "no disjoint pairs")
    ensure(np.array_equal(k[take[:, 0]], k[take[:, 1]]), "different contexts")
    info = dict(
        aligned=timed,
        one_block=len(a),
        proposed=len(ok),
        removed=int((~ok).sum()),
        pairs=len(take),
        products=list(ids),
        selected=digest(a[take, 2].tolist()),
        elapsed_min=int(abs(np.diff(a[take, 3], axis=1)).min()),
    )
    tape = np.stack([r[3] for r in rows])
    b = a[take]
    bars = tape[b[:, :, 0, None], b[:, :, 1, None] + np.arange(2 * w), 1:].reshape(
        -1, 2, 2, w, 4
    )
    common = k[take[:, 0]]
    for j in (0, 1):
        ensure(np.array_equal(visible(bars[:, j]), common[:, 4:]), "coarse mismatch")
    x, y = bars[:, :, 0], bars[:, :, 1]
    # Erase absolute levels separately. Never put the hidden opening quotation into the target.
    x = x - x[:, :, :1, :1]
    y = y - y[:, :, :1, :1]
    info.update(
        uniform=int((common[:, 4:6].sum(1) == 0).sum()),
        identical=int((y[:, 0] == y[:, 1]).all((1, 2)).sum()),
        same_history=int((x[:, 0] == x[:, 1]).all((1, 2)).sum()),
    )
    return common, x, y, info
