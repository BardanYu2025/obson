"""Finite empirical moment check. Only sealed training partitions, no neural model."""

from pathlib import Path
import sys

import numpy as np

from .identity import CFG, ROOT, read, sha, verify, emit


def minute(s):
    return int(np.datetime64(s, "m").astype(int))


def trit(a):
    return np.sign(a).astype(np.int64) + 1


def feature_keys(time, preview, period):
    # This function sees only the three integer fields O,C,H-L.
    o, c, r = preview.transpose(2, 0, 1)
    width = r - abs(o - c)
    assert (o > 0).all() and (c > 0).all() and (width >= 0).all()
    j = np.arange(CFG["start"], CFG["n"] - 1)
    left_ix, right_ix = j - 1, j + 1
    valid = (
        (preview[:, left_ix] == preview[:, right_ix]).all(2)
        & (width[:, left_ix] > 0)
        & (width[:, j] > 0)
        & (time[:, j] - time[:, left_ix] == period)
        & (time[:, right_ix] - time[:, j] == period)
    )
    row, col = np.nonzero(valid)
    t = j[col]
    u = t - 1
    # Local body directions, relative midpoints and relative range.
    key = trit(c[row, u] - o[row, u])
    key = key * 3 + trit(c[row, t] - o[row, t])
    key = key * 3 + trit(o[row, t] + c[row, t] - o[row, u] - c[row, u])
    key = key * 3 + trit(r[row, t] - r[row, u])
    m = CFG["context"]
    # Outer net move unchanged under reversal of interior rows.
    weights = 2 * np.arange(1, m - 1, dtype=np.int64) - (m - 1)
    assert weights.sum() == 0
    assert int(preview.max(initial=0)) < (2**62 // (m * m))
    end = trit(c[:, m - 1] - c[:, 0])
    intensity = trit(r[:, 1 : m - 1] @ weights)
    order = trit(c[:, 1 : m - 1] @ weights)
    base = (key * 3 + end[row]) * 3 + intensity[row]
    return row, t, key, base, base * 3 + order[row]


def batch(x, period):
    time, o, h, lo, c = x.transpose(2, 0, 1)
    preview = np.stack([o, c, h - lo], 2)
    row, t, key, base, order = feature_keys(time, preview, period)

    def offset(j):
        a, b = (
            h[row, j] - np.maximum(o[row, j], c[row, j]),
            np.minimum(o[row, j], c[row, j]) - lo[row, j],
        )
        assert (a >= 0).all() and (b >= 0).all() and (a + b > 0).all()
        return (a - b) / (a + b)

    # Only the two one-bar readers see the signs. Neither sign is a routing key.
    return np.column_stack(
        [row, t, key, base, order, trit(offset(t - 1)), trit(offset(t + 1)), offset(t)]
    )


def panels(folder):
    for f, r in read(ROOT / "configs/tape.json").items():
        assert (folder / f).stat().st_size == r["bytes"]
        assert sha(folder / f) == r["sha256"]
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    runs = read(folder / "runs.json")
    cuts = [minute(CFG[k]) for k in ("read_until", "choose_until", "check_until")]
    n = CFG["n"]
    for period, total in CFG["windows"].items():
        ids, products = [], []
        for p, contract, step, part, start, length in runs:
            if part == "train" and step == int(period):
                seq = range(start, start + length - n + 1, n)
                ids.extend(seq)
                products.extend([p] * len(seq))
        assert len(ids) == total
        ids = np.asarray(ids)
        assert (np.diff(ids) >= n).all()
        starts, ends = tape[ids, 0], tape[ids + n - 1, 0] + int(period) - 1
        a, b = (
            np.searchsorted(cuts, starts, "right"),
            np.searchsorted(cuts, ends, "right"),
        )
        assert (b < 3).all()
        keep = np.flatnonzero(a == b)
        chunks = []
        for ix in np.array_split(keep, (len(keep) + 255) // 256):
            d = batch(tape[ids[ix, None] + np.arange(n)], int(period))
            d[:, 0] = ix[d[:, 0].astype(int)]
            chunks.append(d)
        yield (
            period,
            np.vstack(chunks),
            np.where(a == b, a, -1),
            ends,
            np.asarray(products),
        )


def averages(keys, y, weights, size):
    den = np.bincount(keys, weights=weights, minlength=size)
    num = np.bincount(keys, weights=y * weights, minlength=size)
    return np.divide(num, den, out=np.full(size, np.nan), where=den > 0)


def lookup(index, keys, outcome, weights, size, fallback):
    avg = averages(keys[index], outcome[index], weights[index], size)
    pred = avg[keys]
    return np.where(np.isfinite(pred), pred, fallback)


def losses(panel, stage):
    window, _, local, vol, order, left, right = panel[:, :7].astype(int).T
    outcome = panel[:, 7]
    a, b = (stage[window] == 0), (stage[window] == 1)
    weights = 1 / np.bincount(window)[window]
    # Both readers use exactly the same empirical conditionals and backoff order.
    blind0 = lookup(a, local, outcome, weights, 81, 0.0)
    blind = lookup(a, vol, outcome, weights, 729, blind0)
    errs = [(blind - outcome) ** 2]
    predictions = []
    for side in (left, right):
        key = vol * 3 + side
        value = lookup(a, key, outcome, weights, 2187, blind)
        predictions.append(value)
        errs.append((value - outcome) ** 2)
    # Address depends only on historical paired errors and the current public keys.
    diff = errs[1] - errs[2]
    v0 = lookup(b, local, diff, weights, 81, 0.0)
    v1 = lookup(b, vol, diff, weights, 729, v0)
    v2 = lookup(b, order, diff, weights, 2187, v1)
    routes = np.stack([v0 > 0, v1 > 0, v2 > 0], 1)
    for choice in routes.T:
        errs.append(np.where(choice, errs[2], errs[1]))
    # Two views, diagnostic only.
    errs.append(((predictions[0] + predictions[1]) / 2 - outcome) ** 2)
    # Only a non-achievable lower bound for this pair of readers.
    errs.append(np.minimum(errs[1], errs[2]))
    ids, bins, counts = np.unique(window, return_inverse=True, return_counts=True)
    audit = [routes[:, 1] != routes[:, 2], routes[:, 2]]
    means = np.column_stack([np.bincount(bins, x) / counts for x in errs + audit])
    return ids, counts, means


def result(panel, stage, ends, products):
    names = CFG["names"]
    ids, counts, values = losses(panel, stage)
    test = stage[ids] == 2
    ii, m = ids[test], values[test]
    nr = len(names)
    report = dict(skipped=int((stage == -1).sum()), windows=len(stage), counts=[])
    for k in range(3):
        use = stage[ids] == k
        report["counts"].append(
            dict(
                total=int((stage == k).sum()),
                usable=int(use.sum()),
                questions=int(counts[use].sum()),
            )
        )
    if len(ii) == 0:
        return dict(**report, eligible=False, supports_order=False)

    def summary(x):
        if len(x) == 0:
            return None
        return dict(
            n=len(x),
            errors=dict(zip(names, x[:, :nr].mean(0).tolist())),
            changed=float(x[:, nr].mean()),
            right=float(x[:, nr + 1].mean()),
        )

    group = ends[ii] // (CFG["days"] * 1440)
    weeks, labels, sizes = np.unique(group, return_inverse=True, return_counts=True)
    eff = float(len(m) ** 2 / (sizes.astype(float) ** 2).sum())
    years = ends[ii] < minute(CFG["year_split"])
    by_year = [summary(m[years]), summary(m[~years])]
    by_product = {p: summary(m[products[ii] == p]) for p in sorted(set(products[ii]))}
    baseline = names.index("order")
    delta = m[:, :baseline] - m[:, baseline : baseline + 1]
    sums = np.stack([delta[labels == i].sum(0) for i in range(len(weeks))])
    rng = np.random.default_rng(CFG["seed"])
    sel = rng.integers(len(sizes), size=(CFG["repetitions"], len(sizes)))
    boot = sums[sel].sum(1) / sizes[sel].sum(1)[:, None]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    gap = {
        names[k]: dict(
            mean=float(delta[:, k].mean()), interval=[float(lo[k]), float(hi[k])]
        )
        for k in range(baseline)
    }
    eligible = bool(
        eff >= CFG["minimum_blocks"]
        and all(by_year)
        and all(row["usable"] for row in report["counts"])
    )
    supports = bool(
        eligible
        and (lo > 0).all()
        and all(y["errors"]["order"] < y["errors"]["volatility"] for y in by_year)
    )
    return dict(
        **report,
        eligible=eligible,
        supports_order=supports,
        effective_blocks=eff,
        blocks=len(weeks),
        summary=summary(m),
        contrasts=gap,
        by_year=by_year,
        by_product=by_product,
        block_totals=[
            dict(
                block=int(i), windows=int(n), losses=m[labels == k, :nr].sum(0).tolist()
            )
            for k, (i, n) in enumerate(zip(weeks, sizes))
        ],
    )


def main(source):
    rev = verify()
    assert np.__version__ == "2.3.3"
    output = {}
    for period, p, stage, t, prod in panels(source):
        output[period] = r = result(p, stage, t, prod)
        print(
            period,
            {k: v for k, v in r.items() if k not in ("block_totals", "by_product")},
            flush=True,
        )
    emit("market.json", dict(release=rev, periods=output, real_network=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
