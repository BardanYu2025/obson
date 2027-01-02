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

WIDTHS = (1, 4, 8)
LEVELS = 12


def views(bars):
    # six consecutive segments U L A Y B R, middle Y never used here
    seg = bars[:, [0, 1, 2, 4, 5]]
    net = seg[:, :, -1, 3] - seg[:, :, 0, 0]
    width = seg[:, :, :, 1].max(2) - seg[:, :, :, 2].min(2)
    u, earlier, a, b, r = np.sign(net).T
    # Direction of the background and which side has the larger range on each flank.
    c = 4 * (u + 1) + 2 * (width[:, 2] > width[:, 1]) + (width[:, 3] > width[:, 4])
    close = 2 * (a > 0) + (b > 0)
    outer = 2 * (earlier > 0) + (r > 0)
    keep = (net[:, 1:] != 0).all(1)
    return c, close, outer, keep


def pieces(rows, w):
    records = []
    ncontinuous = 0
    for p, contract, idx, u in rows:
        # use a fresh tiling in every continuous stretch. No sliding, no cherry-picking.
        start = 0
        for end in np.r_[np.flatnonzero(np.diff(u[:, 0]) != 1) + 1, 512]:
            n = (end - start) // (6 * w)
            if n:
                ix = start + np.arange(n) * 6 * w
                ix = ix[u[ix, 0] // SPAN == u[ix + 6 * w - 1, 0] // SPAN]
                if len(ix):
                    records.append((p, contract, idx, u, ix))
                    ncontinuous += len(ix)
            start = end
    ensure(ncontinuous > 0, "no contiguous observations")
    # Build by chunks to keep peak memory small. Preserve exact minute addresses.
    product_ids = {v: i for i, v in enumerate(sorted({p for p, _, _, _ in rows}))}
    allmeta = []
    labels = []
    for j in range(0, len(records), 512):
        group = records[j : j + 512]
        loc = np.concatenate([i + ix for p, c, i, u, ix in group])
        pr = np.concatenate(
            [np.full(len(ix), product_ids[p]) for p, c, i, u, ix in group]
        )
        block = np.concatenate([u[ix, 0] // SPAN for p, c, i, u, ix in group])
        frames = np.concatenate(
            [u[ix[:, None] + np.arange(6 * w), 1:] for p, c, i, u, ix in group]
        )
        v = frames.reshape(-1, 6, w, 4)
        z, near, far, k = views(v)
        meta = np.stack((pr, block, z, near, far, loc), 1)[k]
        allmeta.append(meta)
        labels.append(v[k, 3].reshape(-1, 4 * w))
    m = np.concatenate(allmeta)
    y = np.concatenate(labels)
    ensure(len(m) > 0 and np.all(np.diff(np.sort(m[:, 5])) >= 6 * w), "overlap")
    keys, g = np.unique(m[:, :3], axis=0, return_inverse=True)
    counts = np.stack(
        [
            np.bincount(4 * g + m[:, j], minlength=4 * len(keys)).reshape(-1, 4)
            for j in [3, 4]
        ]
    )
    minimum = counts.min((0, 2))
    keep = minimum[g] > 0
    ensure(keep.any(), "no complete cells")
    weight = minimum[g[keep]].astype(float)
    wn = weight / counts[0, g[keep], m[keep, 3]]
    wf = weight / counts[1, g[keep], m[keep, 4]]
    info = dict(
        continuous=ncontinuous,
        active=len(m),
        used=int(keep.sum()),
        rectangles=int((minimum > 0).sum()),
        matched=int(4 * minimum.sum()),
        products=list(product_ids),
        eligibility=digest([len(m), int(keep.sum())]),
    )
    return m[keep], y[keep], wn, wf, info
