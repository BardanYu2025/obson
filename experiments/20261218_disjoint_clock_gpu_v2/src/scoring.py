"""Calendar-aware summaries and the one prespecified intervention."""

import numpy as np

from .identity import CFG
from .questions import ORIGINAL, event
from .statistics import balanced, dates, intervals, matched, repeated


def rate(hits, den, rows, days):
    # Ratio of totals, with influence at the whole market block.
    if not den.sum():
        return dict(score=None, n=0, hits=0)
    score = hits.sum() / den.sum()
    g = (
        np.bincount(
            np.searchsorted(days, rows[:, 3]),
            weights=hits - score * den,
            minlength=len(days),
        )
        / den.sum()
    )
    return dict(
        score=float(score), n=int(den.sum()), hits=int(hits.sum()), influence=g.tolist()
    )


def turn_report(uv, truth, p, days):
    y = truth["turn"]
    rows = p["turn"]
    if uv.shape != (len(y), 64, 7, 2):
        raise ValueError("turn axes")
    res = repeated(uv, y, p, days)
    guess = event(uv)
    t = y[:, None, :]

    def count(mask, bad):
        hits = (bad & mask[:, None, :]).sum((1, 2))
        return rate(hits, 64 * mask.sum(1), rows, days)

    false = guess != 0
    # Wrong sign on a REAL turn is not a spurious turn on a non-turn.
    res["false"] = count(y == 0, false)
    res["missed"] = count(y != 0, guess == 0)
    res["reversed"] = count(y != 0, guess == -t)
    res["wrong_twice"] = rate(
        ((guess[:, 1:] != t) & (guess[:, :-1] != t) & (t != 0)).sum((1, 2)),
        63 * (y != 0).sum(1),
        rows,
        days,
    )
    for i, k in enumerate(("flat", "one_flat", "same_sign")):
        res[k] = count(truth["kind"] == i, false)
    for k in ("small", "jump"):
        res[k] = dict(
            false=count(truth[k] & (y == 0), false),
            wrong=count(truth[k] & (y != 0), guess != t),
        )
    if sum(res[k]["n"] for k in ("flat", "one_flat", "same_sign")) != res["false"]["n"]:
        raise ValueError("incorrect non-turn partition")
    return res


def summary(table, truth, p):
    if not all(np.isfinite(x).all() for x in table.values()):
        raise FloatingPointError("nonfinite readout")
    days = dates(p)
    out = {}
    for name in ("far", "profile", "opposed"):
        y = truth[name]
        if name == "opposed":
            ok = ((table["first"] == y).astype("f8") + (table["second"] == -y)) * 0.5
            rows = p["opposite"]
        elif name in table:
            ok = table[name] == y
            rows = p["single"]
        else:
            continue
        rec = balanced(y, ok, rows, days, p["names"], ORIGINAL[name])
        if name != "opposed":
            active = truth["activity"] >= np.quantile(truth["activity"], 0.9)
            keep = (y != 0) & active[:, None]
            rec.update(
                active_n=int(keep.sum()),
                active_natural=float(ok[keep].mean()) if keep.any() else None,
            )
        else:
            rec["ties"] = int(truth["opposite_ties"].sum())
        out[name] = rec
    if "turn" in table:
        out.update(
            turn=turn_report(table["turn"], truth, p, days),
            pair=matched(table["pair"], truth["pair"], p["pairs"], days),
            pulse=matched(table["pulse"], truth["pulse"]),
        )
    if "price" in table:
        a = table["price"]
        out["price"] = dict(
            ohlc_log_bp_mae=a[:, :4].mean(0).tolist(),
            quarter_log_bp_mae=a[:, 4:8].mean(0).tolist(),
            parent_p95_log_bp=float(np.quantile(a[:, :4].mean(1), 0.95)),
            invalid_wick_rate=float(a[:, 8].mean()),
            first_open_log_bp_mae=float(a[:, 9].mean()),
        )
    if "regions" in table:
        y = truth["regions"]
        sections = np.array_split(np.arange(481), 3)
        out["regions"] = {}
        for k, ix in zip(("far", "middle", "near"), sections, strict=True):
            valid = y[:, ix] != 0
            hit = (table["regions"][:, ix] == y[:, ix]) & valid
            out["regions"][k] = rate(hit.sum(1), valid.sum(1), p["single"], days)
    if "bands" in table:
        out["range_bands"] = {}
        for i, k in enumerate(("far", "middle", "near")):
            y = truth["bands"][:, i]
            valid = y != 0
            hit = (table["bands"][:, i] == y) & valid
            out["range_bands"][k] = rate(hit.sum(1), valid.sum(1), p["single"], days)
    return out


def difference(a, b):
    return a["score"] - b["score"], np.subtract(a["influence"], b["influence"])


def decide(reports, fixed, p, plan):
    gaps = {}
    for seed in CFG["seeds"]:
        group = reports[str(seed)]
        if set(group) != {"zero", *CFG["arms"]}:
            raise ValueError("missing arm")
        a = group["disjoint"]
        add = lambda tag, u, v, seed=seed: gaps.update(
            {f"{seed}_{tag}": difference(u, v)}
        )
        for method in ("local", "full"):
            for k in ("prior", "aligned", "stop", "zero"):
                add(method + "_" + k, a["order"][method], group[k]["order"][method])
            for k in fixed["order"]:
                add(method + "_" + k, a["order"][method], fixed["order"][k][method])
        for read in ("direct", "structure"):
            for task in ("far", "profile"):
                for k in ("prior", "zero"):
                    add(f"{read}_{task}_{k}", a[read][task], group[k][read][task])
                for k in ("mix", "half"):
                    add(f"{read}_{task}_{k}", a[read][task], fixed[k][task])
        direct = a["direct"]
        prior = group["prior"]["direct"]
        for k in ("turn", "opposed", "pair"):
            add(k, direct[k], prior[k])
            add(k + "_mix", direct[k], fixed["mix"][k])
        add("false", direct["turn"]["false"], prior["turn"]["false"])
        add("false_replaced", a["replace"]["turn"]["false"], direct["turn"]["false"])
        add("pair_wrong", direct["pair"], direct["pair"]["wrong"])
    out = intervals(gaps, dates(p))
    # Preserve an explicit distinction between a missed margin and no precision.
    out["indeterminate_contrasts"] = {
        key: ("zero_variance" if not row["informative"] else "wide")
        for key, row in out["simultaneous"].items()
        if not row["informative"] or row["half_width"] >= CFG["gain"]
    }
    checks = {}
    for seed in CFG["seeds"]:
        row = reports[str(seed)]["disjoint"]["order"]

        def test(k, threshold=0.0, minimum=None, upper=False, seed=seed):
            d = out["simultaneous"][f"{seed}_{k}"]
            if f"{seed}_{k}" in out["indeterminate_contrasts"]:
                return False
            if minimum is not None and d["gap"] < minimum:
                return False
            return bool(d["hi"] < threshold if upper else d["lo"] > threshold)

        def mechanism(k):
            return all(
                test(
                    k + "_" + name,
                    minimum=CFG["gain"] if name in ("prior", "aligned") else None,
                )
                for name in ("prior", "aligned", "stop", "zero")
            )

        g = CFG["guard"]
        keep = {
            k: test(k, -g)
            for k in (
                "turn",
                "direct_far_prior",
                "direct_profile_prior",
                "structure_far_prior",
                "structure_profile_prior",
            )
        }
        keep.update(false=test("false", g, upper=True), four=test("pair_wrong"))
        checks[str(seed)] = dict(
            local=mechanism("local"),
            full=mechanism("full"),
            protected=all(keep.values()),
            individual=keep,
            above_fixed=all(test(f"local_{key}") for key in fixed["order"]),
            above_date=bool(
                plan["new_support"]["clock"]["eligible"]
                and all(
                    row[k]["on_support"] is not None
                    and row[k]["on_support"] > row[k]["wrong_date"]
                    for k in ("local", "full")
                )
            ),
        )
    both = lambda k: all(a[k] for a in checks.values())
    out["checks"] = checks
    out["conclusions"] = dict(
        intervention=both("local"),
        full_window=both("full"),
        safeguards=both("protected"),
        fixed_beaten=both("above_fixed"),
        date_sanity=both("above_date"),
        opposed="unresolved_original_coverage",
        all_exploratory_checks=all(
            both(k) for k in ("local", "full", "protected", "above_fixed", "above_date")
        ),
    )
    out.update(**plan["mandate"], mandate=plan["mandate"])
    return out
