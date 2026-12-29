"""Secondary paired estimates. The original decision is never changed by this file."""

import numpy as np
from .geometry import rank, BASES
from .criteria import factorial
from .identity import CFG

MAIN = ("different_pace", "both_directions", "volume", "position")
SEEDS = ("873-A", "874-A")
# 7 prices, 6 shortcuts, chance and own initialization, two seeds and four criteria.
ALPHA = 0.05 / (2 * 4 * 15)


def signs(x):
    return np.where(abs(x) <= 1e-12, 0, np.sign(x))


def summarize(mask, products, groups, values, info, controls, replicas):
    b = np.unique(groups[mask], return_inverse=True)[1]
    p = np.unique(products[mask], return_inverse=True)[1]
    count = np.bincount(b)
    eff = float(count.sum() ** 2 / (count @ count)) if len(b) else 0
    supported = bool(len(set(p)) >= 20 and eff >= 16 and info["non_ties"] >= 0.5)
    out = dict(
        **info,
        n=int(mask.sum()),
        products=len(set(p)),
        blocks=len(count),
        effective=eff,
        support=supported,
    )
    if (
        "query_reversals" in info
        and min(info["query_reversals"], info["query_continuations"]) < 100
    ):
        out["support"] = supported = False
    if not supported:
        return out
    prod = np.bincount(p)

    # Every method uses identical multipliers and query denominators.
    def stats(array):
        sums = np.bincount(b, weights=array)
        means = np.bincount(p, weights=array) / prod
        deleted = (sums.sum() - sums) / (count.sum() - count)
        return float(array.mean()), float(means.mean()), float(deleted.min()), sums

    out["scores"] = {k: stats(v)[0] for k, v in values.items()}
    out["best_shortcut"] = max(controls, key=out["scores"].get)
    if not replicas:
        return out
    draws = np.random.default_rng(1911).multinomial(
        len(count), np.full(len(count), 1 / len(count)), 10 * CFG["draws"]
    )
    weights = draws / (draws @ count)[:, None]
    out["models"] = {}
    for arm in replicas:
        k = arm + "_"
        deltas = {}
        for name in [*controls, "chance", "initial"]:
            rival = k + "initial" if name == "initial" else name
            x = values[k + "trained"] - values[rival]
            m, prodavg, omit, sums = stats(x)
            low, high = np.quantile(weights @ sums, [ALPHA, 1 - ALPHA])
            deltas[name] = dict(
                mean=m,
                product_average=prodavg,
                omit_min=omit,
                low=float(low),
                high=float(high),
            )
        assert len(deltas) == 15
        passed = all(
            d["mean"] >= 0.02 and min(d["low"], d["product_average"], d["omit_min"]) > 0
            for d in deltas.values()
        )
        out["models"][arm] = dict(contrasts=deltas, passed=passed)
    out["two_A"] = all(out["models"][a]["passed"] for a in SEEDS)
    return out


def score(prices, book, prod, groups, models):
    tests, design, extra, oracle = book
    controls = [*BASES, *extra]
    assert len(controls) == 13
    scores = {**prices, **extra}
    for arm, z in models.items():
        for k, v in z.items():
            scores[arm + "_" + k] = v
    ranks = {k: rank(v) for k, v in scores.items()}
    r = {}
    for label, (y, valid) in tests.items():
        counts = valid.sum(1)
        active = counts > 0

        def mean(z):
            return (z * valid).sum(1)[active] / counts[active]

        nt = float(mean(abs(y)).mean()) if active.any() else 0.0
        vals = {k: 0.5 + 0.5 * mean(y * v) for k, v in ranks.items()}
        vals["chance"] = np.full(active.sum(), 0.5)
        info = dict(non_ties=nt, pairs=int(valid.sum()), known_answer=0.5 + 0.5 * nt)
        r[label] = summarize(
            active, prod, groups, vals, info, controls, models if label in MAIN else {}
        )
    active = design[0]
    both = {}
    contrasts = {}
    for k, v in {**scores, "shortcut_product_of_moves": oracle}.items():
        delta, both[k] = factorial(v, design)
        contrasts[k] = 0.5 + 0.5 * signs(delta)
    both["chance"] = np.full(active.sum(), 1 / 6)
    contrasts["chance"] = np.full(active.sum(), 0.5)
    for k, values in [("both_directions", both), ("mean_interaction", contrasts)]:
        info = dict(
            non_ties=1.0,
            known_answer=1.0,
            query_continuations=int((design[2][active] > 0).sum()),
            query_reversals=int((design[2][active] < 0).sum()),
        )
        r[k] = summarize(
            active, prod, groups, values, info, controls, models if k in MAIN else {}
        )
    for side, tag in [(1, "continuations"), (-1, "reversals")]:
        select = design[0] & (design[2] == side)
        v = {k: a[design[2][active] == side] for k, a in both.items()}
        r[tag] = summarize(select, prod, groups, v, dict(non_ties=1.0), controls, {})
    if models:
        r["supporting_evidence"] = {k: bool(r[k].get("two_A", False)) for k in MAIN}
    return r
