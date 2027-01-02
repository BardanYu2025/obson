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


def episodes(rows, width):
    """Two successive legs of six slots, each slot contains width physical minutes."""
    keys = []
    n = 12 * width
    master = {s: i for i, s in enumerate(sorted(set((p, c) for p, c, *_ in rows)))}
    groups = {p: i for i, p in enumerate(sorted(set(r[0] for r in rows)))}
    for j, (p, c, at, q) in enumerate(rows):
        t = q[:, 0]
        div = np.r_[0, np.flatnonzero(np.diff(t) != 1) + 1, len(q)]
        # Absolute time availability only. A mother contributes to at most one block.
        if t[0] // SPAN != t[-1] // SPAN or t[0] // SPAN == CUT // SPAN:
            continue
        for x, y in zip(div, div[1:]):
            for i in range(x, y - n + 1, n):
                keys.append(
                    (
                        groups[p],
                        master[p, c],
                        t[i] // SPAN,
                        t[i] % 1440,
                        t[i],
                        j,
                        i,
                        at + i,
                    )
                )
    keys = np.asarray(keys, np.int64)
    ensure(len(keys) > 0 and np.all(np.diff(np.sort(keys[:, 7])) >= n), "non-overlap")
    # Define a pairing of days without access to any price or direction, at fixed clock.
    _, lab = np.unique(keys[:, :4], axis=0, return_inverse=True)
    idx = np.lexsort((np.random.default_rng(250).random(len(keys)), lab))
    sizes = np.bincount(lab)
    starts = sizes.cumsum() - sizes
    ix = np.arange(sum(sizes // 2)) * 2 + np.repeat(
        starts - 2 * ((sizes // 2).cumsum() - sizes // 2), sizes // 2
    )
    pair = idx[ix[:, None] + np.arange(2)]
    used = keys[pair]
    ok = (used[:, 0, 5] != used[:, 1, 5]) & (
        np.abs(used[:, 0, 4] - used[:, 1, 4]) >= 1440
    )
    used = used[ok]
    ensure(
        used.size and np.array_equal(used[:, 0, :4], used[:, 1, :4]),
        "empty or ambiguous match",
    )
    ensure(np.unique(used[:, :, 7]).size == 2 * len(used), "reuse")
    tape = np.stack([r[3] for r in rows])
    bars = tape[used[:, :, 5, None], used[:, :, 6, None] + np.arange(n)]
    ensure(np.all(np.diff(bars[:, :, :, 0], axis=2) == 1), "gap")
    ensure(np.array_equal(bars[:, :, 0, 0], used[:, :, 4]), "day")
    info = dict(
        n=len(used),
        candidates=len(keys),
        proposed=len(pair),
        excluded=int((~ok).sum()),
        mothers=len(np.unique(used[:, :, 5])),
        first=int(used[:, :, 2].min()),
        last=int(used[:, :, 2].max()),
        eligible_products=list(groups),
        used_products=[k for k, i in groups.items() if i in np.unique(used[:, :, 0])],
        selected=digest(used[:, :, 7].tolist()),
    )
    return used[:, 0, :4], bars[:, :, :, 1:], info
