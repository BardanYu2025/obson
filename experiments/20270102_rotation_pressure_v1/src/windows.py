"""Admissible historical tapes. Never loads a network."""

import numpy as np
from base import ensure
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


def addresses(rows, n):
    """A decision is wholly inside a physical session, including previous close."""
    meta = []
    products = sorted(set(r[0] for r in rows))
    for j, (p, c, i, q) in enumerate(rows):
        t = q[:, 0]
        b = t[0] // SPAN
        if b != t[-1] // SPAN or b == CUT // SPAN:
            continue
        div = np.r_[0, np.flatnonzero(np.diff(t) != 1) + 1, len(t)]
        for a, z in zip(div, div[1:]):
            # Leave one real previous close. Never need another contract.
            for start in range(a + 1, z - n + 1, n + 1):
                meta.append((j, start, b, products.index(p), i + start))
    rows_ = np.asarray(meta, dtype=np.int64)
    ensure(len(rows_) and (np.diff(np.sort(rows_[:, 4])) >= n + 1).all(), "reuse")
    return rows_, [p for j, p in enumerate(products) if j in rows_[:, 3]]
