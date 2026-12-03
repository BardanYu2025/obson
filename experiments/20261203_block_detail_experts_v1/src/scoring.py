"""Final paired, complete-panel decision. Relative evidence and use gates are distinct."""

import math
import numpy as np


def metrics(price, truth, wall, anchor, tick, weeks, design):
    if price.shape != truth.shape or price.shape[1:] != (64, 4):
        raise ValueError("Incomplete price panel")
    for x in (price, truth):
        if not (
            np.isfinite(x).all()
            and (x > 0).all()
            and (x[:, :, 1] >= np.maximum(x[:, :, 0], x[:, :, 3])).all()
            and (x[:, :, 2] <= np.minimum(x[:, :, 0], x[:, :, 3])).all()
        ):
            raise ValueError("Invalid OHLC")
    d, pred = np.diff(truth[:, :, 3], axis=1), np.diff(price[:, :, 3], axis=1)
    linked = np.diff(wall, axis=1) == 1
    actual = np.sign(d) * linked
    guessed = np.sign(pred) * linked
    true_turn = actual[:, :-1] * actual[:, 1:] < 0
    pred_turn = guessed[:, :-1] * guessed[:, 1:] < 0
    hit = true_turn & pred_turn & (actual[:, 1:] == guessed[:, 1:])
    flat = linked & (d == 0)
    up, down = actual > 0, actual < 0
    truth_span = np.ptp(truth[:, :, 3], axis=1)
    if not (
        np.all(truth_span > 0)
        and up.any()
        and down.any()
        and flat.any()
        and true_turn.any()
        and np.all(tick > 0)
    ):
        raise ValueError("Insufficient scoring support")
    span = np.ptp(price[:, :, 3], axis=1) / truth_span
    xc = price[:, :, 3] - price[:, :, 3].mean(axis=1, keepdims=True)
    yc = truth[:, :, 3] - truth[:, :, 3].mean(axis=1, keepdims=True)
    denom = np.sqrt((xc**2).sum(1) * (yc**2).sum(1))
    rho = np.divide((xc * yc).sum(1), denom, out=np.zeros_like(denom), where=denom > 0)
    mae = np.abs(price / truth - 1).mean((0, 1))
    flat_mae = np.abs(anchor[:, None, None] / truth - 1).mean((0, 1))
    if np.any(flat_mae <= 0):
        raise ValueError("Undefined flat price baseline")
    n, p, h = (int(x.sum()) for x in (true_turn, pred_turn, hit))
    low, high = design["absolute_gate"]["span_band"]
    by_week = {
        str(int(w)): [int(true_turn[weeks == w].sum()), int(hit[weeks == w].sum())]
        for w in np.unique(weeks)
    }
    return {
        "windows": len(price),
        "turns": n,
        "called": p,
        "hits": h,
        "turn_recall": h / n,
        "precision": h / max(p, 1),
        "false_per_true": (p - h) / n,
        "flat_count": int(flat.sum()),
        "flat_false": float(
            (flat & (np.abs(pred) >= tick[:, None] / 2)).sum() / flat.sum()
        ),
        "up": int(up.sum()),
        "down": int(down.sum()),
        "direction": float(((guessed[up] > 0).mean() + (guessed[down] < 0).mean()) / 2),
        "price_mae": mae.tolist(),
        "price_over_flat": (mae / flat_mae).tolist(),
        "span_fraction": float(((span >= low) & (span <= high)).mean()),
        "correlation": float(np.median(rho)),
        "weeks": by_week,
    }


def block_metrics(price, truth, wall, weeks):
    """The middle minute counts only when both legs are continuous and inside the same block."""
    linked = np.diff(wall, axis=1) == 1
    t = np.sign(np.diff(truth[:, :, 3], axis=1)) * linked
    p = np.sign(np.diff(price[:, :, 3], axis=1)) * linked
    true_turn = t[:, :-1] * t[:, 1:] < 0
    call = p[:, :-1] * p[:, 1:] < 0
    hit = true_turn & call & (t[:, 1:] == p[:, 1:])
    left = np.arange(62)
    inner = left // 16 == (left + 2) // 16
    result = {}
    for name, mask in (("interior", inner), ("seam", ~inner)):
        n, called, hits = (int(v[:, mask].sum()) for v in (true_turn, call, hit))
        if not n:
            raise ValueError("No true turns in " + name)
        result[name] = {
            "turns": n,
            "called": called,
            "hits": hits,
            "false": called - hits,
            "weekly": {
                str(int(w)): [
                    int(x[weeks == w][:, mask].sum()) for x in (true_turn, hit)
                ]
                for w in np.unique(weeks)
            },
        }
    log_error = np.log(price[:, :, 3] / truth[:, :, 3]).reshape(-1, 4, 16)
    result["level_rmse_bp"] = float(1e4 * np.sqrt(np.mean(log_error.mean(axis=2) ** 2)))
    return result


def compare(candidate, baseline, design):
    a, b = candidate["post"], baseline["post"]
    if candidate["guard_support"] != baseline["guard_support"] or set(
        candidate["guards"]
    ) != set(baseline["guards"]):
        raise ValueError("Different old-task support")
    if any(a[k] != b[k] for k in ("windows", "turns", "up", "down", "flat_count")):
        raise ValueError("Different market support")
    inside, ref = a["interior"], b["interior"]
    weeks = [
        w for w, (n, _) in ref["weekly"].items() if n >= design["min_turns_per_week"]
    ]
    wins = sum(inside["weekly"][w][1] > ref["weekly"][w][1] for w in weeks)
    safety = {}
    for k in ("interior", "seam"):
        x, y = a[k], b[k]
        if {w: v[0] for w, v in x["weekly"].items()} != {
            w: v[0] for w, v in y["weekly"].items()
        } or x["turns"] != y["turns"]:
            raise ValueError("Different block support")
        safety[k + "_false"] = (
            x["false"] - y["false"] <= design["max_extra_false_per_true"] * y["turns"]
        )
    safety.update(
        precision=inside["hits"] / max(1, inside["called"])
        >= ref["hits"] / max(1, ref["called"]) - design["max_precision_drop"] - 1e-12,
        flat=a["flat_false"]
        <= b["flat_false"] + design["max_flat_false_half_tick_increase"] + 1e-12,
        four_prices=all(
            x <= y * design["max_price_error_multiplier"] + 1e-15
            for x, y in zip(a["price_mae"], b["price_mae"])
        ),
        span=a["span_fraction"]
        >= b["span_fraction"] - design["max_span_pass_drop"] - 1e-12,
        correlation=a["correlation"]
        >= b["correlation"] - design["max_correlation_drop"] - 1e-12,
        direction=a["direction"]
        >= b["direction"] - design["max_direction_recall_drop"] - 1e-12,
    )
    safety.update(
        {
            k: v <= baseline["guards"][k] * design["protection_ratio"] + 1e-12
            for k, v in candidate["guards"].items()
        }
    )
    return {
        "gain_hits": inside["hits"] - ref["hits"],
        "support": inside["turns"],
        "week_wins": wins,
        "eligible_weeks": len(weeks),
        "stable": len(weeks) >= design["min_weeks"]
        and wins >= math.ceil(len(weeks) * design["weekly_positive_fraction"]),
        "guards": safety,
        "protected": all(safety.values()),
    }


def absolute(score, design):
    p, g = score["post"], design["absolute_gate"]
    return dict(
        four_prices=max(p["price_over_flat"]) <= g["max_price_ratio"],
        span=p["span_fraction"] >= g["min_span_fraction"],
        correlation=p["correlation"] >= g["min_correlation"],
        direction=p["direction"] >= g["min_direction_recall"],
    )


def judgement(fixed, gated, parent, design):
    fp = compare(fixed, parent, design)
    gf = compare(gated, fixed, design)
    gp = compare(gated, parent, design)
    fa, ga = absolute(fixed, design), absolute(gated, design)
    fl, gl, pl = (s["post"]["level_rmse_bp"] for s in (fixed, gated, parent))
    fixed_ok = (
        fp["protected"]
        and all(fa.values())
        and fl <= pl * (1 - design["min_level_improvement"])
        and fp["gain_hits"] >= -design["fixed_max_interior_drop"] * fp["support"]
    )
    dynamic, constant = gated["post"]["interior"], gated["static_gate_post"]["interior"]
    if dynamic["turns"] != constant["turns"]:
        raise ValueError("Static-gate counterfactual support differs")
    gate_gain = dynamic["hits"] - constant["hits"]
    conditional = (
        gate_gain >= math.ceil(design["min_conditional_gain"] * dynamic["turns"])
        and dynamic["false"] - constant["false"]
        <= design["max_extra_false_per_true"] * dynamic["turns"]
    )
    gated_ok = (
        conditional
        and all(
            x["protected"]
            and x["stable"]
            and x["gain_hits"] >= math.ceil(design["min_interior_gain"] * x["support"])
            for x in (gf, gp)
        )
        and all(ga.values())
        and gl <= pl * (1 - design["min_level_improvement"])
        and gl <= fl * design["max_level_ratio"]
    )
    return dict(
        conditional_gate_gain_hits=gate_gain,
        conditional_gate_pass=conditional,
        fixed_vs_parent=fp,
        gated_vs_fixed=gf,
        gated_vs_parent=gp,
        fixed_absolute=fa,
        gated_absolute=ga,
        fixed_pass=fixed_ok,
        gated_pass=gated_ok,
    )


def verdict(outcomes, design):
    if set(outcomes) != set(design["sources"]):
        raise ValueError("Both paired seeds required")
    selected = (
        "gated"
        if all(x["gated_pass"] for x in outcomes.values())
        else "fixed"
        if all(x["fixed_pass"] for x in outcomes.values())
        else "parent"
    )
    return {
        "decision": selected,
        "per_seed": outcomes,
        "automatic_extension": False,
        "eligible_for_independent_confirmation": selected != "parent",
    }
