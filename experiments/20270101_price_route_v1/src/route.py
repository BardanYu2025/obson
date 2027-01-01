"""Price interval geometry only. No weights or forecasts."""

from pathlib import Path
import sys
import numpy as np
from base import ROOT, digest, ensure, read, save, sha
from frames import CUT, forbidden, parent_runs

SPAN = 28 * 1440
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


# A sample is uniform in log-price width. Equal boundary points have zero mass.
def split(x):
    o, h, low, c = x.T
    w = h - low
    ensure(
        np.isfinite(x).all()
        and (low <= np.minimum(o, c)).all()
        and (h >= np.maximum(o, c)).all(),
        "bar",
    )
    first = low + w / 3
    second = low + 2 * w / 3
    edges = np.unique(np.r_[o, c, low, h, first, second])
    left = np.searchsorted(edges, low)
    sizes = np.searchsorted(edges, h) - left
    t = np.repeat(np.arange(len(o)), sizes)
    j = left[t] + np.arange(len(t)) - (sizes.cumsum() - sizes)[t]
    p = edges[j]
    role = 2 * (o[t] > p) + (c[t] > p)
    part = (first[t] <= p).astype(int) + (second[t] <= p)
    return w, t, j, role, part, np.diff(edges)[j]


def preceding(j):
    order = np.argsort(j, kind="stable")
    before = np.full(len(order) + 1, len(order), dtype=int)
    same = j[order[:-1]] == j[order[1:]]
    before[order[1:][same]] = order[:-1][same]
    return before


def compact(key, a):
    order = np.argsort(key, kind="stable")
    s = key[order]
    i = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    return s[i], np.add.reduceat(a[order], i)


def routed(n, t, role, mass, prior, label):
    # Keep the exact joint law of (query role, first role, bridge bucket).
    # Then forget the exact coordinate inside that bucket. Sparse composition.
    state = np.r_[4 * t + label, 4 * n]
    tt = np.r_[t, n]
    rr = np.r_[role, 4]
    i = prior[:-1]
    a0 = 25 * t + 5 * role + rr[i]
    src = state[i]
    dst = tt[i] * 5 + rr[i]
    A = 25 * n
    B = (n + 1) * 5
    left, u = compact(src * A + a0, mass)
    right, v = compact(
        np.r_[state[:-1] * B + dst, state[-1] * B + B - 1], np.r_[mass, 1.0]
    )
    source = left // A
    row = right // B
    denom = np.bincount(row, weights=v, minlength=4 * n + 1)
    v /= denom[row]
    counts = np.bincount(row, minlength=4 * n + 1)
    sizes = counts[source]
    ensure((sizes > 0).all(), "unreachable state")
    a = np.repeat(np.arange(len(left)), sizes)
    b = (
        (np.cumsum(counts) - counts)[source[a]]
        + np.arange(len(a))
        - (np.cumsum(sizes) - sizes)[a]
    )
    key = left[a] % A
    k = right[b] % B
    return key // 25, key % 25 * 5 + k % 5, k // 5, u[a] * v[b]


def targets(n, t, role, mass, prior):
    rr = np.r_[role, 4]
    tt = np.r_[t, n]
    i = prior[:-1]
    k = prior[i]
    return t, role * 25 + rr[i] * 5 + rr[k], tt[k], mass


def impossible(x, z):
    t, _, k, _ = z
    hi = np.r_[x[:, 1], np.inf]
    lo = np.r_[x[:, 2], -np.inf]
    return np.minimum(hi[t], hi[k]) <= np.maximum(lo[t], lo[k])


def control(x, z, w):
    ok = ~impossible(x, z)
    a, b, c, d = [u[ok] for u in z]
    den = np.bincount(a, weights=d, minlength=len(w))
    ensure((den[w > 0] > 0).all(), "empty support")
    return a, b, c, d * w[a] / den[a]


def distance(n, w, a, b, field):
    size = (n + 1) if field == 2 else 125
    key = np.r_[a[0] * size + a[field], b[0] * size + b[field]]
    i, delta = compact(key, np.r_[a[3], -b[3]])
    return np.bincount(i // size, weights=np.abs(delta) * 0.5, minlength=n)


def widths(t, mass, w):
    actual = np.bincount(t, weights=mass, minlength=len(w))
    ensure(np.allclose(actual, w, atol=1e-9, rtol=1e-10), "row sums")


def summary(x):
    n = len(x)
    w, t, j, role, part, mass = split(x)
    if not len(t):
        return None
    widths(t, mass, w)
    before = preceding(j)
    truth = targets(n, t, role, mass, before)
    ensure(not impossible(x, truth).any(), "price continuity")
    latest = np.r_[t, n][before[:-1]]
    previous = truth[2]
    # Count connected pieces, not distinct pairs, in the two-link map per query.
    pieces = int(
        1
        + np.count_nonzero(
            (np.diff(t) != 0) | (np.diff(latest) != 0) | (np.diff(previous) != 0)
        )
    )
    ensure(pieces <= 5 * n, "piece bound")
    y = dict(
        bars=n,
        flat=int((w == 0).sum()),
        pieces=pieces / n,
        first=float(mass[latest != n].sum() / w.sum()),
        second=float(mass[previous != n].sum() / w.sum()),
        far=float(mass[(t - previous) >= 64].sum() / w.sum()),
    )
    pool = routed(n, t, role, mass, before, np.zeros_like(t))
    y["disjoint"] = float(pool[3][impossible(x, pool)].sum() / w.sum())
    for name, z in [
        ("pool", pool),
        ("clip", control(x, pool, w)),
        ("side", routed(n, t, role, mass, before, role)),
        ("thirds", routed(n, t, role, mass, before, part)),
    ]:
        widths(z[0], z[3], w)
        for m, field in [("address", 2), ("sides", 1)]:
            diff = distance(n, w, truth, z, field)
            ensure((diff <= w + 1e-8).all(), "TV")
            a = w > 0
            y[name + "_" + m] = float(diff.sum() / w.sum())
            y[name + "_" + m + "_equal"] = float((diff[a] / w[a]).mean())
    return y


def panel(rows):
    stats = []
    for i, (p, _, _, raw) in enumerate(rows):
        # No time resampling. Each target uses only itself and earlier intervals.
        x = 1e4 * np.log(raw[:, 1:].astype(float) / raw[0, 1])
        y = summary(x)
        if y is not None:
            stats.append((p, raw[-1, 0] // SPAN, y))
        if (i + 1) % 2000 == 0:
            print("processed", i + 1, flush=True)
    ensure(stats, "data")
    keys = stats[0][-1].keys()
    v = {k: np.array([s[2][k] for s in stats]) for k in keys}

    def summarize(x):
        entry = dict(
            mean=float(x.mean()),
            p50=float(np.median(x)),
            p95=float(np.quantile(x, 0.95)),
            maximum=float(x.max()),
        )
        for k, n in [("product", 0), ("block", 1)]:
            ids = np.array([s[n] for s in stats])
            totals = [x[ids == i].sum() for i in np.unique(ids)]
            entry[k] = dict(
                n=len(totals),
                wins=int(np.count_nonzero(np.array(totals) > 0)),
                drop_best=float((sum(totals) - max(totals)) / len(x)),
            )
        return entry

    for field in ["address", "sides", "address_equal", "sides_equal"]:
        for alt in ["pool", "thirds"]:
            v[alt + "_minus_side_" + field] = v[alt + "_" + field] - v["side_" + field]
    return dict(
        total=len(rows),
        used=len(stats),
        flat=int(v["flat"].sum()) + (len(rows) - len(stats)) * 512,
        stats={k: summarize(x) for k, x in v.items()},
    )


def main(tape, pack, out):
    ensure(not out.exists(), "output exists")
    rel = ROOT / "release.json"
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "address mismatch")
    result = dict(
        release=sha(rel), addresses=ids, panels={k: panel(panels[k]) for k in COUNTS}
    )
    save(out, result)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
