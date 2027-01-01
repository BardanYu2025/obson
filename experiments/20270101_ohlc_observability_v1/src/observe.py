"""Identification bounds and adjacent dependence. No neural execution."""

from pathlib import Path
import sys
import numpy as np
from base import ROOT, digest, ensure, read, save, sha
from frames import CUT, forbidden, parent_runs

from numpy.lib.stride_tricks import sliding_window_view as windows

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


INF = np.iinfo(np.int64).max


def same_run(t, size):
    # Timestamps strictly increasing in whole minutes, so this also excludes breaks.
    return (t[:, size - 1 :] - t[:, : t.shape[1] - size + 1]) == size - 1


def bounds(x, body, constraints):
    """All feasible intervals per coordinate under constraints on rolling maxima.
    For the lower price extreme use negative prices and minus min(open,close).
    """
    ensure((x >= body).all(), "body")
    obs = []
    upper = np.full_like(x, INF)
    for width, keep in constraints:
        mx = windows(x, width, axis=1).max(axis=-1)
        ensure(keep.shape == mx.shape, "shape")
        obs.append((width, keep, mx))
        vals = np.where(keep, mx, INF)
        for j in range(width):
            a = upper[:, j : j + mx.shape[1]]
            np.minimum(a, vals, out=a)
    forced = np.zeros_like(x, dtype=bool)
    for width, keep, mx in obs:
        chart = windows(upper, width, axis=1)
        ensure((chart.max(-1)[keep] == mx[keep]).all(), "envelope witness")
        choices = chart == mx[..., None]
        one = keep & (choices.sum(-1) == 1)
        for j in range(width):
            forced[:, j : j + mx.shape[1]] |= one & choices[..., j]
    lower = np.where(forced, upper, body)
    ensure(((lower <= x) & (x <= upper)).all(), "inclusion")
    return lower, upper


def views(t):
    specs = {}
    for width in (5, 15):
        keep = same_run(t, width)
        specs[f"fixed{width}"] = [
            (width, keep & ((np.arange(keep.shape[1]) % width) == 0))
        ]
        specs[f"rolling{width}"] = [(width, keep)]
    specs["both"] = specs["rolling5"] + specs["rolling15"]
    return specs


def identify(batch):
    t, o, h, low, c = batch.transpose(2, 0, 1)
    # Score identical minutes in all views, no break in the 29-bar neighborhood.
    eligible = np.pad(same_run(t, 29), ((0, 0), (14, 14)))
    hi = np.maximum(o, c)
    lo = np.minimum(o, c)
    result = {}
    intervals = {}
    for name, spec in views(t).items():
        a, b = bounds(h, hi, spec)
        d, e = bounds(-low, -lo, spec)
        a, b, d, e = intervals[name] = tuple(v[eligible] for v in [a, b, d, e])
        ensure((b < INF).all() and (e < 0).all(), "uncovered prices")
        joint = (a == b) & (d == e)
        wick = ((h > hi) | (low < lo))[eligible]
        result[name] = dict(
            n=int(eligible.sum()),
            high=int((a == b).sum()),
            low=int((d == e).sum()),
            joint=int(joint.sum()),
            with_wick=int(wick.sum()),
            joint_with_wick=int((joint & wick).sum()),
            width_bp_sum=float(1e4 * (np.log(b / a) + np.log(d / e)).sum()),
        )
    for rich, weak in [
        ("rolling5", "fixed5"),
        ("rolling15", "fixed15"),
        ("rolling5", "rolling15"),
        ("fixed5", "fixed15"),
        ("both", "rolling5"),
        ("rolling5", "both"),
    ]:
        for i, (r, w) in enumerate(zip(intervals[rich], intervals[weak])):
            ensure((r >= w if i % 2 == 0 else r <= w).all(), "nested bounds")
    return result


def triples(batch):
    q = batch.reshape(-1, 3, 5)
    q = q[(q[:, 2, 0] - q[:, 0, 0]) == 2]
    return q


def matched(q, across):
    # q is restricted to one product and contract.
    x = q[:, 1]
    day = x[:, 0] // 1440
    quarter = (x[:, 0] % 1440) // 15
    keys = np.column_stack((x[:, 1:], quarter))
    by = np.lexsort((x[:, 0], *keys.T))
    if across:
        # First observed occurrence per calendar date and key, then successive dates.
        by = by[
            np.r_[
                True,
                np.any(keys[by[1:]] != keys[by[:-1]], 1)
                | (day[by[1:]] != day[by[:-1]]),
            ]
        ]
    else:
        keys = np.column_stack((keys, day))
    cut = np.r_[True, np.any(keys[by[1:]] != keys[by[:-1]], 1)]
    pos = np.arange(len(by))
    odd = (pos - np.maximum.accumulate(np.where(cut, pos, 0))) % 2 == 1
    i = by[pos[odd] - 1]
    j = by[odd]
    ensure(
        (x[i, 1:] == x[j, 1:]).all()
        and (quarter[i] == quarter[j]).all()
        and ((day[i] != day[j]) == across).all()
        and (x[i, 0] < x[j, 0]).all(),
        "matching",
    )
    return i, j


def scores(q, i, j):
    changes = {}
    for key, values in [
        ("range", q[:, :, 2] - q[:, :, 3]),
        ("body", q[:, :, 4] - q[:, :, 1]),
    ]:
        signs = np.sign(values[i] - values[j])
        changes[key] = signs[:, 0] * signs[:, 2]
    return changes


def count(a):
    return dict(
        n=int(len(a)),
        plus=int((a > 0).sum()),
        minus=int((a < 0).sum()),
        zero=int((a == 0).sum()),
    )


def paired(data, across):
    by = {}
    for p, c, q in data:
        if not len(q):
            continue
        i, j = matched(q, across)
        for key, v in scores(q, i, j).items():
            by.setdefault(key, []).append((p, q[j, 1, 0] // (28 * 1440), v))
    out = {}
    for key, items in by.items():
        combined = np.concatenate([v for _, _, v in items])
        product = np.concatenate([np.full(len(v), p) for p, _, v in items])
        block = np.concatenate([a for _, a, v in items])
        out[key] = dict(
            total=count(combined),
            product={str(k): count(combined[product == k]) for k in np.unique(product)},
            block={str(k): count(combined[block == k]) for k in np.unique(block)},
        )
    return out


def panel(rows):
    measures = {}
    data = []
    from itertools import groupby

    for (p, c), group in groupby(rows, key=lambda r: r[:2]):
        q = np.stack([r[-1][:510] for r in group])
        ensure((np.diff(q[:, :, 0].reshape(-1)) > 0).all(), "contract order")
        for start in range(0, len(q), 128):
            for view, values in identify(q[start : start + 128]).items():
                s = measures.setdefault(view, {})
                for k, v in values.items():
                    s[k] = s.get(k, 0) + v
        data.append((p, c, triples(q)))
    return dict(
        windows=len(rows),
        products=len(set(r[0] for r in rows)),
        triples=sum(len(q) for _, _, q in data),
        identified=measures,
        across_date=paired(data, True),
        same_date=paired(data, False),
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
