"""Interventions act only within complete already observed intervals."""

import numpy as np
from base import ensure
from frames import view


def order(rows):
    # [segments, minutes inside segment, O/H/L/C]
    top = rows[:, :, 1] == rows[:, :, 1].max(1, keepdims=True)
    low = rows[:, :, 2] == rows[:, :, 2].min(1, keepdims=True)
    first_top = top.argmax(1)
    first_low = low.argmax(1)
    last_top = rows.shape[1] - 1 - top[:, ::-1].argmax(1)
    last_low = rows.shape[1] - 1 - low[:, ::-1].argmax(1)
    return (last_top < first_low).astype(int) - (last_low < first_top).astype(int)


def reverse(x):
    return x[::-1][:, [3, 1, 2, 0]]


def complexity(x):
    hi = x[:, 1].max()
    lo = x[:, 2].min()
    s = np.sign(2 * x[:, 3] - hi - lo)
    s = s[s != 0]
    return bool(4 * abs(x[-1, 3] - x[0, 0]) <= hi - lo and (s[1:] != s[:-1]).sum() >= 4)


def slots(good):
    # zero based starts, include 0-11 and 16-27
    a = np.flatnonzero(good[:12])
    b = np.flatnonzero(good[16:28])
    if len(a) and len(b):
        return int(a[0]), int(b[0] + 16)
    return None


def check_versions(x, five, fifteen, ab):
    v = x.reshape(32, 15, 4)
    w = five.reshape(32, 3, 4)
    y = order(v)
    z = order(w)
    ensure(np.all((z == 0) | (z == y)), "coarse certainty")
    closed = fifteen[:, 0] == fifteen[:, 3]
    visible = (z != 0) & closed
    hidden = (y != 0) & (z == 0) & closed
    good = closed & (y != 0)
    unchanged = (w == w[:, ::-1][:, :, [3, 1, 2, 0]]).all(axis=(1, 2))
    ensure(not (unchanged & visible).any(), "both visible and identical")
    cnt = dict(
        identical_five=int((good & unchanged).sum()),
        any_identical_five=bool((good & unchanged).any()),
        total=32,
        closed=int(closed.sum()),
        fine=int(good.sum()),
        visible=int(visible.sum()),
        fine_only=int(hidden.sum()),
        any_fine=bool(good.any()),
        any_visible=bool(visible.any()),
        any_fine_only=bool(hidden.any()),
        any_two_fine=slots(good) is not None,
        any_two_hidden=slots(hidden) is not None,
    )
    # Verify all closed segments with fine order, including fine-only examples.
    if good.any():
        a = v[good]
        rv = a[:, ::-1][:, :, [3, 1, 2, 0]]
        rw = w[good][:, ::-1][:, :, [3, 1, 2, 0]]
        ensure(np.array_equal(view(rv, 15), fifteen[good]), "15")
        ensure(np.array_equal(view(rv, 5), rw.reshape(-1, 4)), "5")
        ensure(np.array_equal(order(rv), -y[good]), "1 order flip")
        ensure(np.array_equal(order(rw), -z[good]), "5 order flip")
        ensure(
            np.array_equal(a[:, 0, 0], rv[:, 0, 0])
            and np.array_equal(a[:, -1, 3], rv[:, -1, 3]),
            "seams",
        )
        before = a[:, 1:, 0] - a[:, :-1, 3]
        after = rv[:, 1:, 0] - rv[:, :-1, 3]
        ensure(np.array_equal(before, -after[:, ::-1]), "gaps")
        k = np.flatnonzero(good)[0]
        if not ab:
            ab.extend([int(k), int(y[k]), int(z[k])])
    loc = slots(visible)
    if loc is None:
        return cnt, None
    i, j = loc
    sign = int(y[i] * y[j])
    naive = int(np.sign(w[i, 0, 3] - w[i, 2, 0]) * np.sign(w[j, 0, 3] - w[j, 2, 0]))
    # Four versions count as a single matched family. No version goes in the data cache.
    for k in (i, j):
        ensure(np.array_equal(reverse(reverse(v[k])), v[k]), "involution")
    results = []
    for early, late in ((0, 0), (1, 0), (0, 1), (1, 1)):
        changed = v.copy()
        if early:
            changed[i] = reverse(v[i])
        if late:
            changed[j] = reverse(v[j])
        ensure(np.array_equal(changed[28:], v[28:]), "tail")
        for scale in (1, 5):
            u = order(view(changed, scale).reshape(32, 15 // scale, 4))
            results.append(int(u[i] * u[j]))
    ensure(
        results == [sign, sign, -sign, -sign, -sign, -sign, sign, sign], "four versions"
    )
    return cnt, (i, j, sign, naive)
