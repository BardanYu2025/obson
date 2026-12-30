"""Compare the ranking implied by an interval question with its additive projection."""

import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from address import quotes
from base import ROOT, read, sha, save, verify, ensure, norm, quiet
from interior import prepare, measure, selections, NAMES

LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SUB = (1, 2, 4, 16, 64, 256)
NEW = ("votes", "projection", "ranks", "excluded")
CASES = ("five", "close_pair")


def raw_edges(x, h):
    return np.sign(x[:, h:] - x[:, :-h]).astype("f8")


def average_rank(x):
    # Centered midranks. Equal data receive the exact same rank.
    order = np.argsort(x, axis=1, kind="stable")
    s = np.take_along_axis(x, order, axis=1)
    cut = s[:, 1:] != s[:, :-1]
    j = np.arange(1, x.shape[1])
    left = np.maximum.accumulate(np.column_stack([np.zeros(len(x)), j * cut]), 1)
    right = np.minimum.accumulate(
        np.column_stack([np.where(cut, j, x.shape[1]), np.full(len(x), x.shape[1])])[
            :, ::-1
        ],
        1,
    )[:, ::-1]
    y = np.empty(x.shape, dtype="f8")
    np.put_along_axis(y, order, (left + right - x.shape[1]) / 2, 1)
    return y


def additive_factor(n, lags):
    # Constraint p[0]=0 removes the unique constant null direction.
    lap = np.zeros((n, n))
    for h in lags:
        i = np.arange(n - h)
        w = 1 / ((n - h) * len(lags))
        lap[i, i] += w
        lap[i + h, i + h] += w
        lap[i, i + h] -= w
        lap[i + h, i] -= w
    return np.linalg.inv(np.linalg.cholesky(lap[1:, 1:])).T


def projection(x, factor, lags=LAGS):
    # If L=B'B=CC', dot(B'v C^-T, B'w C^-T) in row notation equals v'Pw.
    n, m = x.shape
    rhs = np.zeros((n, m))
    energy = np.zeros(n)
    for h in lags:
        t = raw_edges(x, h)
        w = 1 / ((m - h) * len(lags))
        rhs[:, h:] += t * w
        rhs[:, :-h] -= t * w
        energy += np.einsum("ij,ij->i", t, t) * w
    return rhs[:, 1:] @ factor, energy


def cosine_at(v, q, pool):
    out = np.empty(pool.shape)
    for j in range(0, len(q), 256):
        sl = slice(j, j + 256)
        out[sl] = np.einsum("ij,ikj->ik", v[q[sl]], v[pool[sl]])
    return out


def edge_scores(x, q, pool, lags=LAGS):
    out = np.zeros(pool.shape)
    for j in range(0, len(q), 256):
        sl = slice(j, j + 256)
        b = len(q[sl])
        a = x[q[sl]]
        t = x[pool[sl].ravel()]
        num = np.zeros((b, pool.shape[1]))
        aa = np.zeros(b)
        bb = np.zeros_like(num)
        for h in lags:
            u = raw_edges(a, h)
            v = raw_edges(t, h).reshape(b, pool.shape[1], -1)
            num += np.einsum("ij,ikj->ik", u, v) / u.shape[1]
            aa += np.einsum("ij,ij->i", u, u) / u.shape[1]
            bb += np.einsum("ikj,ikj->ik", v, v) / u.shape[1]
        den = np.sqrt(aa[:, None] * bb)
        out[sl] = num / np.where(den > 0, den, 1)
    return out


def similarities(x, pro, ranks, q, pool):
    return dict(
        votes=edge_scores(x, q, pool),
        projection=cosine_at(pro, q, pool),
        ranks=cosine_at(ranks, q, pool),
        excluded=edge_scores(x, q, pool, SUB),
    )


def get_data(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def inputs(base, d, ans):
    meta = read(ROOT / "configs/inputs.json")
    path = base / "bars.i8"
    for file, stamp in [(path, meta["tape"])] + [
        (d / k, v) for k, v in meta["files"].items()
    ]:
        ensure(
            file.stat().st_size == stamp["bytes"] and sha(file) == stamp["sha256"],
            str(file),
        )
    ensure(
        sha(ans) == meta["answers"] == meta["seal"]["answers"]
        and sha(d / "key.json") == meta["seal"]["key"],
        "prior anonymous deck or answers",
    )
    tape = np.memmap(path, mode="r", dtype="<i8").reshape(-1, 5)
    a = SimpleNamespace(**get_data(d / "addresses.npz"))
    a.m = len(a.history)
    ensure(
        (a.m, len(a.queries)) == (meta["history_count"], meta["query_count"]),
        "coverage",
    )
    ensure(a.offsets.min() >= 0 and a.offsets.max() + 511 < len(tape), "offset")
    return tape, a


def intervals(g, diffs):
    _, labels = np.unique(g, return_inverse=True)
    b = np.bincount(labels)
    w = np.random.default_rng(21005).multinomial(
        len(b), np.full(len(b), 1 / len(b)), 12000
    )
    sums = np.stack([np.bincount(labels, weights=d) for d in diffs], 1)
    means = (w @ sums) / (w @ b)[:, None]
    t = 0.025 / 12
    return len(labels) ** 2 / float(b @ b), np.quantile(means, [t, 1 - t], axis=0)


def stats(y, sel, blocks):
    # One selected physical candidate per method, scene and query.
    v = {k: a[sel] * 100 for k, a in y.items()}
    d = {
        k: v["votes"][:, 0, 0] - v[k][:, 0, 0] for k in ("price", "projection", "ranks")
    }
    d["excluded vs price"] = v["excluded"][:, 0, 0] - v["price"][:, 0, 0]
    for k in ("873-A", "874-A"):
        d["turns vs " + k] = v["votes"][:, 0, -1] - v[k][:, 0, -1]
    eff, ci = intervals(blocks[sel], list(d.values()))
    rec = {
        k: dict(
            mean=float(x.mean()),
            ci=ci[:, j].tolist(),
            improved_equal_worse=[
                int(f.sum()) for f in (x > 1e-12, abs(x) <= 1e-12, x < -1e-12)
            ],
        )
        for j, (k, x) in enumerate(d.items())
    }
    return dict(
        n=int(sel.sum()),
        effective=eff,
        means={k: x.mean(0).tolist() for k, x in v.items()},
        paired=rec,
        meets_numeric_conditions=bool(
            eff >= 16 and d["price"].mean() >= 1 and ci[0].min() > 0
        ),
    )


def utility(tape, idx):
    parts = [np.empty((len(idx.offsets), 512 // w)) for w in (8, 32, 128)]
    strata = []
    for j in range(0, len(idx.offsets), 256):
        sl = slice(j, j + 256)
        a = quotes(tape, idx.offsets[sl])
        strata.append(quiet(a))
        for w, out in zip((8, 32, 128), parts, strict=True):
            sign = np.sign(a[:, w - 1 :: w, 3] - a[:, ::w, 0])
            out[sl] = (sign - sign.mean(1, keepdims=True)) / np.sqrt(2 * sign.shape[1])
    return prepare(tape, idx, parts), np.concatenate(strata)


def panel(name, tape, idx, scores, suite, ids, cos, x, pro, ranks, val, quiet_rows):
    q = scores[name + "_query"]
    lib = scores[name + "_library"]
    ensure(
        tape[idx.offsets[lib] + 511, 0].max() < tape[idx.offsets[q], 0].min(),
        "time order",
    )
    ensure(
        np.isin(ids, lib).all() and (idx.products[ids] != idx.products[q, None]).all(),
        "forbidden rows",
    )
    ensure(
        ids.shape == cos.shape == (len(q), 5) and (np.diff(cos, axis=1) <= 0).all(),
        "pool",
    )
    existing = scores[name + "_shortlist_cos"]
    sims = {k: existing[:, j] for j, k in enumerate(suite)}
    sims.update(similarities(x, pro, ranks, q, ids))
    ensure(
        all(np.isfinite(s).all() and abs(s).max() <= 1 + 1e-10 for s in sims.values()),
        "cosine",
    )
    pick, near, gaps = selections(ids, cos, sims)
    np.testing.assert_array_equal(near, scores[name + "_near"])
    pool = measure(val, q, ids)
    rows = np.arange(len(q))
    y = {}
    for j, k in enumerate(sims):
        at = np.argmax(ids[:, :, None] == pick[k][:, None, :], axis=1)
        np.testing.assert_array_equal(ids[rows[:, None], at], pick[k])
        y[k] = pool[rows[:, None], at]
        if k in suite:
            np.testing.assert_array_equal(pick[k], scores[name + "_selected"][:, j, 1:])
            np.testing.assert_allclose(
                y[k], scores[name + "_by_query"][:, j, 1:], rtol=0, atol=1e-12
            )
    out = {}
    for tag, sel in [("all", np.ones(len(q), bool)), ("complex", quiet_rows[q])]:
        r = stats(y, sel, idx.blocks[q - idx.m])
        # Hindsight only. Is the candidate set itself already exhausted?
        best = pool[sel, :, 0].max(1)
        r["hindsight_order_ceiling"] = float(100 * best.mean())
        r["price_first_already_best"] = float((pool[sel, 0, 0] >= best - 1e-12).mean())
        r["agreement_with_votes"] = {
            k: (pick[k][sel] == pick["votes"][sel]).mean(0).tolist() for k in pick
        }
        r["same_as_projection_on_order_and_turns"] = [
            int(
                (
                    (abs(y["votes"][sel, 0, j] - y["projection"][sel, 0, j])) <= 1e-12
                ).sum()
            )
            for j in (0, 7)
        ]
        out[tag] = r
    return out


def agreement(y, correct):
    diff = (y[:, 0] - y[:, 1]) * correct
    return dict(
        n=len(diff),
        win=int((diff > 1e-12).sum()),
        tie=int((abs(diff) <= 1e-12).sum()),
        loss=int((diff < -1e-12).sum()),
    )


def external(deck, answers, x, pro, ranks, idx, val):
    ensure(len(deck) == len(answers) == 120, "blind size")
    rows = [(k, a) for k, a in zip(deck, answers, strict=True) if k["repeat"] == -1]
    ensure(
        len(rows) == 108 and len(set(k["q"] for k, a in rows)) == 108, "unique cards"
    )
    q = np.array([k["q"] + idx.m for k, a in rows])
    pool = np.array([[k["l"], k["r"]] for k, a in rows])
    cand = np.array([1 if a[0] == "L" else -1 if a[0] == "R" else 0 for k, a in rows])
    use = np.array([a[1] for k, a in rows])
    utility_both = measure(val, q, pool)
    s = similarities(x, pro, ranks, q, pool)
    s.update(order=utility_both[:, :, 0], turns=utility_both[:, :, -1])
    return dict(
        first=len(rows),
        neither=int((use == "N").sum()),
        both=int((use == "B").sum()),
        preference={k: agreement(v[cand != 0], cand[cand != 0]) for k, v in s.items()},
        single_usable={
            k: agreement(
                v[np.isin(use, ["L", "R"])],
                np.where(use[np.isin(use, ["L", "R"])] == "L", 1, -1),
            )
            for k, v in s.items()
        },
    )


def main(base, d, ans, out):
    release = verify()
    tape, idx = inputs(base, d, ans)
    x = tape[idx.offsets[:, None] + np.arange(512), 4]
    factor = additive_factor(512, LAGS)
    pro = np.empty((len(x), 511))
    ranks = np.empty_like(x, dtype="f8")
    fraction = []
    for j in range(0, len(x), 256):
        sl = slice(j, j + 256)
        y, den = projection(x[sl], factor)
        frac = (y * y).sum(1) / np.where(den > 0, den, 1)
        ensure(frac.max() < 1 + 1e-10, "projection energy")
        fraction.extend(frac[den > 0].tolist())
        pro[sl] = norm(y)
        ranks[sl] = norm(average_rank(x[sl]))
    val, quiet_rows = utility(tape, idx)
    np.testing.assert_array_equal(
        quiet_rows[idx.m :], get_data(d / "checks.npz")["complex"]
    )
    scores = get_data(d / "supplement.npz")
    suite = read(d / "supplement.json")["methods"]
    ensure(len(suite) == 13 and not set(suite).intersection(NEW), "suite")
    tab = get_data(d / "price/rank.npz")
    ext = get_data(d / "additional/price/extra.npz")
    rep = dict(
        release=release,
        scenes=CASES,
        metrics=NAMES,
        zero_windows=len(x) - len(fraction),
        projected_fraction_p10_50_90=np.quantile(fraction, [0.1, 0.5, 0.9]).tolist(),
        panels={},
    )
    for name, ids, cos in [
        ("main", tab["top"], tab["cos"]),
        ("unseen", ext["unseen_top"], ext["unseen_cos"]),
    ]:
        rep["panels"][name] = panel(
            name, tape, idx, scores, suite, ids, cos, x, pro, ranks, val, quiet_rows
        )
    rep["pass_screen"] = all(
        a["meets_numeric_conditions"] for a in rep["panels"]["main"].values()
    )
    rep["descriptive_only"] = external(
        read(d / "key.json")["deck"], read(ans), x, pro, ranks, idx, val
    )
    save(out, rep)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
