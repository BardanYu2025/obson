"""Predeclared paired progress from each MoE's own frozen 8192-step prices."""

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
