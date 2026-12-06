"""Predeclared paired development tests for the crossed MoE experiment."""

import numpy as np

from .evaluation import compare


def range_error(panel):
    p, t = panel["price"], panel["truth"]
    error = (p[:, :, 1] - p[:, :, 2]) - (t[:, :, 1] - t[:, :, 2])
    return float(np.mean(np.abs(error) / panel["tick"][:, None]))


def strong_hits(scores):
    interior = scores["interior"]
    return (
        interior["hits"]
        - interior["price_at_turn"]["hits_with_either_leg_below_half_tick"]
    )


def paired(seed, before, after, baseline, final, config):
    for k in config["panel_keys"]:
        np.testing.assert_array_equal(baseline[k], final[k])
    result = compare(after, before, config)
    # Absolute usability is separate from improvement over the same seed.
    checks = result["checks"]
    absolute = {k: checks.pop(k) for k in list(checks) if k.startswith("absolute_")}
    first, last = range_error(baseline), range_error(final)
    checks["range_error"] = last <= first * config["range_mae_ratio"]
    checks["strong_turns"] = strong_hits(after) > strong_hits(before)
    result.update(
        seed=seed,
        range_mae_ticks=[first, last],
        strong_turns=[strong_hits(before), strong_hits(after)],
        absolute_quality=absolute,
        baseline_step=config["parent_step"],
        final_step=config["steps"],
    )
    result["pass"] = all(checks.values())
    return result


def verdict(pairs, seeds):
    if set(pairs) != {str(s) for s in seeds}:
        raise ValueError("Both distinct seed pairs are required")
    if any(pairs[str(s)]["seed"] != s for s in seeds):
        raise ValueError("Mismatched paired seed")
    if all(row["pass"] for row in pairs.values()):
        return "paired_progress"
    if any(max(row["gains"]) > 0 for row in pairs.values()):
        return "partial_gains_below_gate"
    return "no_primary_gain"


def metrics_for_contrast(s):
    return {
        "four": s["four_hits"],
        "interior": s["interior"]["hits"],
        "far": s["slices"]["age"]["33-64"]["hits"],
        "flat_false_rate": s["flat_false"],
        "strong": strong_hits(s),
    }


def targeted(seed, before, after, baseline, final, cfg, same_budget=False):
    """Evaluate true far peaks and valleys, counting seam turns in the age bucket."""
    row = paired(seed, before, after, baseline, final, cfg)
    old, new = [s["slices"]["age"]["33-64"] for s in (before, after)]
    n = old["true_turns"]
    if n != new["true_turns"] or not n:
        raise ValueError("Unmatched far turns")
    far = new["hits"] - old["hits"]
    far_false = (new["calls"] - new["hits"]) - (old["calls"] - old["hits"])
    needed = int(np.ceil(n * cfg["far_min_gain"]))
    row["far"] = dict(gain=far, minimum=needed, support=n, extra_false=far_false)
    row["checks"].update(far=far >= needed, far_false=far_false <= 0.05 * n)
    if same_budget:
        row["baseline_step"] = cfg["steps"]
        row["thresholds"][0] = -int(
            np.floor(before["bars"] * cfg["vs_control_four_tolerance"])
        )
        row["checks"]["price_and_turn"] = all(
            g >= t for g, t in zip(row["gains"], row["thresholds"], strict=True)
        )
    row["pass"] = all(row["checks"].values())
    return row


def factorial(scores):
    """Within-seed simple effects and interaction in natural units on the same panel."""
    values = {k: metrics_for_contrast(v) for k, v in scores.items()}
    pairs = {
        "writer_with_original_loss": ("memory", "control"),
        "writer_with_order_loss": ("combined", "order"),
        "order_with_original_writer": ("order", "control"),
        "order_with_minute_writer": ("combined", "memory"),
    }
    effects = {
        key: {m: values[a][m] - values[b][m] for m in values[a]}
        for key, (a, b) in pairs.items()
    }
    effects["interaction"] = {
        m: effects["writer_with_order_loss"][m]
        - effects["writer_with_original_loss"][m]
        for m in values["control"]
    }
    return effects


def conclude(results, cfg):
    seeds = {str(s) for s in cfg["seeds"]}
    if set(results) != seeds:
        raise ValueError("Both seeds are required")
    for key, arms in results.items():
        if set(arms) != set(cfg["variants"]) or any(
            row["parent"]["seed"] != int(key)
            or (v != "control" and row["control"]["seed"] != int(key))
            for v, row in arms.items()
        ):
            raise ValueError("Missing arm or wrong seed")
    qualified = [
        v
        for v in cfg["variants"]
        if v != "control"
        and all(
            results[s][v]["parent"]["pass"] and results[s][v]["control"]["pass"]
            for s in seeds
        )
    ]
    time_only = all(results[s]["control"]["parent"]["pass"] for s in seeds)
    if qualified:
        decision = "eligible_for_independent_confirmation"
    elif time_only:
        decision = "time_only_progress"
    else:
        decision = "stop_this_architecture_and_loss_comparison"
    return dict(
        qualified_variants=qualified, time_only_passed_both=time_only, decision=decision
    )
