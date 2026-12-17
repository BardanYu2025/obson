"""Matched 28-day calendar clusters. No step, timestamp or seed counts as a new market."""

import numpy as np
from .identity import CFG
from .questions import ORIGINAL, event


def dates(p):
    return np.unique(
        np.concatenate(
            [p[key][:, 3] for key in ("single", "opposite", "turn", "pairs")]
        )
    )


def scalar(x, rows, days):
    x = np.asarray(x, dtype=float)
    mu = float(x.mean())
    g = np.bincount(
        np.searchsorted(days, rows[:, 3]),
        weights=(x - mu) / len(x),
        minlength=len(days),
    )
    return dict(score=mu, influence=g.tolist())


def balanced(y, ok, rows, days, names, anchor):
    # Each product and each non-zero direction within it have equal mass.
    if ok.shape != y.shape or len(rows) != len(ok):
        raise ValueError("alignment")
    detail = {}
    mu = []
    phi = np.zeros(len(days))
    at = np.searchsorted(days, rows[:, 3])
    for pr in np.unique(rows[:, 2]):
        i = np.flatnonzero(rows[:, 2] == pr)
        positive = y[i] == 1
        negative = y[i] == -1
        masks = (negative, positive)
        count = [int(v.sum()) for v in masks]
        valid = all(count)
        scores = []
        for group, n in zip(masks, count, strict=True):
            if not n:
                scores.append(None)
                continue
            v = (ok[i] * group).sum(1)
            avg = float(v.sum() / n)
            scores.append(avg)
            if valid:
                mu.append(avg)
                phi += np.bincount(
                    at[i], weights=(v - avg * group.sum(1)) / n, minlength=len(days)
                )
        detail[str(names[pr])] = dict(n=count, score=scores, included=valid)
    if not mu:
        raise ValueError("No two-sided product")
    valid = y != 0

    def natural(x):
        denom = valid[:, x].sum()
        return float((ok[:, x] * valid[:, x]).sum() / denom) if denom else None

    return dict(
        score=float(np.mean(mu)),
        influence=(phi / len(mu)).tolist(),
        n=int(valid.sum()),
        other=int((~valid).sum()),
        natural=natural(slice(None)),
        legacy_natural=natural(anchor),
        by_position_count=valid.sum(0).tolist(),
        by_position_hits=(ok * valid).sum(0).tolist(),
        by_product=detail,
    )


def cells(y, a, b):
    # Return per-history sufficient statistics for the two-class double-hit F1.
    counts = []
    for s in (1, -1):
        actual = np.broadcast_to(y[:, None, :] == s, a.shape)
        called = (a == s) | (b == s)
        hit = actual & (a == s) & (b == s)
        counts.append(np.stack([v.sum((1, 2)) for v in (actual, called, hit)], axis=1))
    return np.stack(counts, axis=1)


def fscore(c, rows, days):
    total = c.sum(0)
    t, p, h = total.T
    den = (t + p).clip(min=1)
    score = 2 * h / den
    # Derivative of the ratio with respect to each whole-block multiplicity.
    drift = (2 * c[:, :, 2] - score * (c[:, :, 0] + c[:, :, 1])) / den
    g = np.bincount(
        np.searchsorted(days, rows[:, 3]), weights=drift.mean(1), minlength=len(days)
    )
    return dict(score=float(score.mean()), influence=g.tolist(), counts=total.tolist())


def repeated(uv, y, p, days):
    rows = p["turn"]
    a = event(uv)
    t = y[:, None, :]
    out = fscore(cells(y, a[:, :-1], a[:, 1:]), rows, days)
    out.update(
        single=fscore(cells(y, a, a), rows, days),
        boundary=fscore(cells(y, a[:, 31:32], a[:, 32:33]), rows, days),
        wrong=fscore(cells(y, a[p["swap"], :-1], a[p["swap"], 1:]), rows, days),
        flips=float((a[:, 1:] != a[:, :-1]).mean()),
        nonturn=int((y == 0).sum()),
        miss=int(((a != t) & (t != 0)).sum()),
        false_alarm=int(((a != 0) & (a != t)).sum()),
        position_correct=(a == t).mean((0, 1)).tolist(),
        phase_correct=(a == t).mean((0, 2)).tolist(),
        next_when_correct=float(
            ((a[:, 1:] == t) & (a[:, :-1] == t) & (t != 0)).sum()
            / max(1, ((a[:, :-1] == t) & (t != 0)).sum())
        ),
    )
    return out


def matched(uv, y, rows=None, days=None):
    if uv.shape != (len(y), 2, 5, 2):
        raise ValueError("five successive addresses per side")
    p = event(uv)
    ok = p == y[:, :, None]
    four = ok[:, :, 2:4].all((1, 2))
    margin = y[:, :, None] * (uv[..., 0] - uv[..., 1]) / 2
    out = dict(
        single=float(ok.mean()),
        four=int(four.sum()),
        score=float(four.mean()),
        pairs=len(y),
        both_each=ok[:, :, 2:4].all(2).mean(0).tolist(),
        all_ten=int(ok.all((1, 2)).sum()),
        switch=int(ok[:, :, :2].all((1, 2)).sum()),
        margin=float(margin.mean()),
        phase_hits=ok.sum((0, 1)).tolist(),
    )
    if rows is not None:
        # Exact within-pair orientation randomization. Same contract, date block, position and size.
        # The two labels are opposite. Hold predictions fixed, reverse the two histories half the time.
        reverse = (p[:, ::-1, 2:4] == y[:, :, None]).all((1, 2))
        null = (four.astype(float) + reverse) / 2
        out.update(scalar(four, rows, days), wrong=scalar(null, rows, days))
    return out


def metrics(table, truth, p):
    days = dates(p)
    results = {}
    for name in ("far", "profile", "opposed"):
        y = truth[name]
        if name == "opposed":
            ok = 0.5 * ((table["first"] == y).astype(float) + (table["second"] == -y))
            rows = p["opposite"]
        elif name in table:
            ok = table[name] == y
            rows = p["single"]
        else:
            continue
        rec = balanced(y, ok, rows, days, p["names"], ORIGINAL[name])
        if name != "opposed":
            active = truth["activity"] >= np.quantile(truth["activity"], 0.9)
            mask = (y != 0) & active[:, None]
            rec["active_n"] = int(mask.sum())
            rec["active_natural"] = float(ok[mask].mean()) if mask.any() else None
        else:
            rec["ties"] = int(truth["opposite_ties"].sum())
        results[name] = rec
    results.update(
        turn=repeated(table["turn"], truth["turn"], p, days),
        pair=matched(table["pair"], truth["pair"], p["pairs"], days),
        pulse=matched(table["pulse"], truth["pulse"]),
    )
    if "price" in table:
        a = table["price"]
        results["price"] = dict(
            ohlc_log_bp_mae=a[:, :4].mean(0).tolist(),
            quarter_log_bp_mae=a[:, 4:8].mean(0).tolist(),
            parent_p95_log_bp=float(np.quantile(a[:, :4].mean(1), 0.95)),
            invalid_wick_rate=float(a[:, 8].mean()),
            first_open_log_bp_mae=float(a[:, 9].mean()),
        )
    return results


def intervals(gaps, days):
    # Paired cluster bootstrap of the centered influence functions, same weights across all tests.
    n = len(days)
    if n < 2:
        raise ValueError("too few calendar blocks")
    phi = np.asarray([q[1] for q in gaps.values()]).T
    if phi.shape[0] != n or not np.isfinite(phi).all() or abs(phi.sum(0)).max() > 1e-7:
        raise ValueError("uncentered influence")
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    rep = rng.multinomial(n, np.full(n, 1 / n), size=CFG["resamples"])
    se = np.linalg.norm(phi, axis=0) * np.sqrt(n / (n - 1))
    simulation = (rep - 1) @ phi * np.sqrt(n / (n - 1))
    active = se > 1e-12
    critical = (
        float(
            np.quantile(
                abs(simulation[:, active] / se[active]).max(1), 1 - CFG["alpha"]
            )
        )
        if active.any()
        else 0.0
    )
    week = np.unique(days // 2, return_inverse=True)[1]
    batch = np.zeros((int(week.max()) + 1, phi.shape[1]))
    np.add.at(batch, week, phi)
    wide = np.linalg.norm(batch, axis=0) * np.sqrt(len(batch) / max(1, len(batch) - 1))
    out = {}
    for j, (key, (v, _)) in enumerate(gaps.items()):
        half = critical * se[j]
        out[key] = dict(
            gap=float(v),
            lo=float(v - half),
            hi=float(v + half),
            half_width=float(half),
            se56=float(wide[j]),
            informative=bool(active[j]),
        )
    return dict(days=days.tolist(), critical=critical, simultaneous=out)


def decide(reports, fixed, p):
    gaps = {}
    for seed in CFG["seeds"]:
        items = reports[str(seed)]
        for method in ("direct", "ridge"):
            for key in ("far", "profile", "opposed", "turn", "pair"):

                def get(k):
                    if k == "wrong":
                        return items["B_" + method][key]["wrong"]
                    if k.startswith(("mix", "close")):
                        return fixed[k][key]
                    return items[k + "_" + method][key]

                for a, b in [
                    ("B", "A"),
                    ("B", "C"),
                    ("C", "A"),
                    ("B", "zeroB"),
                    ("A", "zeroA"),
                    ("B", "mix" + str(CFG["width"])),
                    ("A", "mix" + str(CFG["compact"])),
                    *(
                        [
                            ("B", "close" + str(CFG["width"])),
                            ("A", "close" + str(CFG["compact"])),
                        ]
                        if key != "profile"
                        else []
                    ),
                    *([("B", "wrong")] if key in ("turn", "pair") else []),
                ]:
                    u, v = get(a), get(b)
                    gaps[f"{seed}_{method}_{key}_{a}_{b}"] = (
                        u["score"] - v["score"],
                        np.subtract(u["influence"], v["influence"]),
                    )
                u, v = items["B_ridge"][key], items["B_direct"][key]
                gaps[f"{seed}_B_{key}_ridge_direct"] = (
                    u["score"] - v["score"],
                    np.subtract(u["influence"], v["influence"]),
                )
    report = intervals(gaps, dates(p))
    table = report["simultaneous"]
    decisions = {}
    for seed in CFG["seeds"]:

        def test(task, other="A", method="ridge", gain=0.0, floor=0.0, max_width=None):
            m = table[f"{seed}_{method}_{task}_B_{other}"]
            return bool(
                m["informative"]
                and m["lo"] > floor
                and (gain is None or m["gap"] >= gain)
                and (max_width is None or m["half_width"] < max_width)
            )

        row = {}
        for task, protect in [("far", "profile"), ("profile", "far")]:
            row[task] = dict(
                gain=test(task, gain=CFG["gain"], max_width=CFG["gain"]),
                zero=test(task, "zeroB"),
                protected=all(
                    test(k, gain=None, floor=-CFG["guard"], max_width=CFG["guard"])
                    for k in (protect, "opposed")
                ),
                above_fixed=test(task, "mix" + str(CFG["width"])),
            )
        row["stable"] = dict(
            gain=test(
                "turn",
                method="direct",
                gain=CFG["stable_gain"],
                max_width=CFG["stable_gain"],
            ),
            zero=test("turn", "zeroB", "direct"),
            wrong=test("turn", "wrong", "direct"),
            pair=test("pair", "wrong", "direct"),
            above_fixed=test("turn", "mix" + str(CFG["width"]), "direct"),
        )
        decisions[str(seed)] = row
    passes = {
        key: all(all(q[key].values()) for q in decisions.values())
        for key in ("far", "profile", "stable")
    }
    relative = {
        key: all(
            all(value for label, value in q[key].items() if label != "above_fixed")
            for q in decisions.values()
        )
        for key in passes
    }
    # Failure to clear a guard or an imprecise comparison is never equivalence.
    explain = {}
    for seed in CFG["seeds"]:

        def state(key, threshold):
            v = table[key]
            if not v["informative"] or v["half_width"] >= threshold:
                return "unresolved"
            if v["lo"] > 0:
                return "higher"
            if v["hi"] < 0:
                return "lower"
            return "unresolved"

        explain[str(seed)] = {
            task: {
                "storage_training": state(f"{seed}_ridge_{task}_B_A", CFG["gain"]),
                "offline_compression_cost": state(
                    f"{seed}_ridge_{task}_B_C", CFG["gain"]
                ),
                "same_size_alternatives": state(
                    f"{seed}_ridge_{task}_C_A", CFG["gain"]
                ),
                "reader_gap": state(f"{seed}_B_{task}_ridge_direct", CFG["gain"]),
            }
            for task in ("far", "profile", "opposed", "turn", "pair")
        }
    report.update(
        diagnostics=explain,
        checks=decisions,
        passed=passes,
        relative_evidence=relative,
        scope="independent_review_only"
        if (passes["far"] or passes["profile"]) and passes["stable"]
        else "no_promotion",
        final_opened=False,
    )
    return report
