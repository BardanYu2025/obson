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


def assess(panel, design):
    a = panel["joint"]
    passed = {}
    for name in ("point", "source"):
        b = panel[name]
        if any(
            a[k] != b[k] for k in ("windows", "turns", "flat_count", "up", "down")
        ) or {w: x[0] for w, x in a["weeks"].items()} != {
            w: x[0] for w, x in b["weeks"].items()
        }:
            raise ValueError("The two readouts do not share the same truth")
        passed[name] = {
            "turn_gain": a["turn_recall"]
            >= b["turn_recall"] + design["min_turn_recall_gain"] - 1e-12,
            "precision": a["precision"]
            >= b["precision"] - design["max_precision_drop"] - 1e-12,
            "false_turns": a["false_per_true"]
            <= b["false_per_true"] + design["max_extra_false_turns_per_true"] + 1e-12,
            "flat_false": a["flat_false"]
            <= b["flat_false"] + design["max_flat_false_half_tick_increase"] + 1e-12,
            "each_price": all(
                x <= y * design["max_price_error_multiplier"] + 1e-15
                for x, y in zip(a["price_mae"], b["price_mae"])
            ),
            "span": a["span_fraction"]
            >= b["span_fraction"] - design["max_span_pass_drop"] - 1e-12,
            "correlation": a["correlation"]
            >= b["correlation"] - design["max_correlation_drop"] - 1e-12,
            "direction": a["direction"]
            >= b["direction"] - design["max_direction_recall_drop"] - 1e-12,
        }
    weeks = [w for w, x in a["weeks"].items() if x[0] >= design["min_turns_per_week"]]
    wins = sum(a["weeks"][w][1] > panel["point"]["weeks"][w][1] for w in weeks)
    enough = len(weeks) >= design["min_weeks"]
    stable = enough and wins >= math.ceil(
        len(weeks) * design["weekly_positive_fraction"]
    )
    g = design["absolute_gate"]
    absolute = {
        "each_price": max(a["price_over_flat"]) <= g["max_price_ratio"],
        "span": a["span_fraction"] >= g["min_span_fraction"],
        "correlation": a["correlation"] >= g["min_correlation"],
        "direction": a["direction"] >= g["min_direction_recall"],
    }
    return {
        "relative_checks": passed,
        "eligible_weeks": len(weeks),
        "winning_weeks": wins,
        "support_ok": enough,
        "weekly_stable": stable,
        "effective": stable and all(all(v.values()) for v in passed.values()),
        "absolute_checks": absolute,
        "absolute_pass": all(absolute.values()),
    }


def verdict(results, design):
    if set(results) != set(design["sources"]):
        raise ValueError("Decision requires all four sources")
    arms = {
        arm: all(results[f"{arm}-{seed}"]["effective"] for seed in (42, 43))
        for arm in ("P2", "P3")
    }
    qualified = all(v["absolute_pass"] for v in results.values())
    status = (
        "insufficient_support"
        if not all(v["support_ok"] for v in results.values())
        else "effective_both"
        if all(arms.values())
        else "effective_one"
        if any(arms.values())
        else "stop_no_reproducible_gain"
    )
    return {
        "decision": status,
        "effective_by_architecture": arms,
        "joint_all_absolute_pass": qualified,
        "eligible_for_independent_confirmation": all(arms.values()) and qualified,
        "automatic_extension": False,
        "per_source": results,
    }
