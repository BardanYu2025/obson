"""No learned model. Exact paired non-overlap, scoped to a single frozen market region."""

from collections import defaultdict

import numpy as np

W = 7 * 1440
B = 4 * W
N = 735


def exact(times, lag):
    # All 735 row matches must map to a consecutive segment in this run.
    n = len(times)
    j = times.searchsorted(times + lag)
    ok = (j < n) & (times[np.minimum(j, n - 1)] == times + lag)
    failures = np.r_[0, (~ok).cumsum()]
    start = np.flatnonzero(failures[N:] == failures[:-N])
    if not len(start):
        return start, start
    start = start[j[start + N - 1] - j[start] == N - 1]
    return start, j[start]


def parents(a, runs, region):
    if region not in ("train", "calibration", "development"):
        raise ValueError(region)
    groups = defaultdict(list)
    for pr, c, period, split, start, n in runs:
        if split != region or period != 1 or n < 2 * N:
            continue
        assert pr not in ("IF", "OI", "SA", "sn", "lh")
        t = a["m"][start : start + n].astype(np.int64)
        if not np.all(t // B >= 0):
            raise ValueError("bad clock")
        assert (np.diff(t) > 0).all()
        cuts = np.r_[
            0,
            1
            + np.flatnonzero(
                (
                    (np.diff(t // B) != 0)
                    | (
                        np.diff(
                            t.astype("datetime64[m]")
                            .astype("datetime64[Y]")
                            .astype(int)
                        )
                        != 0
                    )
                )
            ),
            n,
        ]
        for i, j in zip(cuts[:-1], cuts[1:]):
            if j - i >= 2 * N:
                groups[pr, int(t[i] // B)].append((c, start + int(i), t[i:j]))
    rows = []
    for (pr, block), parts in sorted(groups.items()):
        busy = np.zeros(B, dtype=bool)
        for lag in (W, 2 * W, 3 * W):
            choices = []
            for c, start, t in parts:
                first, second = exact(t, lag)
                if len(first):
                    choices.append((int(t[first[0]]), c, start, t, first, second))
            for _, c, start, t, f, s in sorted(choices, key=lambda v: v[:3]):
                pos = 0
                while pos < len(f):
                    left, right = f[pos], s[pos]
                    x, y = t[left : left + N], t[right : right + N]
                    if x[-1] >= y[0]:
                        pos += 1
                        continue
                    if busy[x[0] % B] or busy[y[0] % B]:
                        pos += 1
                        continue
                    k = np.flatnonzero(
                        busy[x[0] % B : x[-1] % B + 1] | busy[y[0] % B : y[-1] % B + 1]
                    )
                    if len(k):
                        pos = int(t[f].searchsorted(x[0] + k[-1] + 1))
                        continue
                    assert np.all(y - x == lag) and x[0] // B == y[-1] // B == block
                    for window in (x, y):
                        busy[window[0] % B : window[-1] % B + 1] = True
                    rows.append(
                        (pr, c, block, int(start + left), int(start + right), lag // W)
                    )
                    pos = int(f.searchsorted(left + N))
    return rows
