"""Same native center, same two signed legs, paired market-block uncertainty."""

import numpy as np

from .market import CONFIG

STAGES = ("local", "last", "z", "decoder")


def turns(legs):
    if legs.ndim != 2 or not np.isfinite(legs).all():
        raise ValueError("Scoring requires finite two-dimensional native moves")
    direction = (legs > 0.5).astype(np.int8) - (legs < -0.5).astype(np.int8)
    left, right = direction[:, :-1], direction[:, 1:]
    return np.where(left * right == -1, left, 0), (left == 0) | (right == 0)


def block_counts(truth, pred, blocks):
    if truth.shape != pred.shape or len(blocks) != len(truth):
        raise ValueError("Nonpaired evaluation")
    t, flat = turns(truth)
    p, _ = turns(pred)
    trend = (t == 0) & ~flat
    masks = (
        t == 1,
        t == -1,
        p == 1,
        p == -1,
        (t == 1) & (p == 1),
        (t == -1) & (p == -1),
        flat,
        trend,
        flat & (p != 0),
        trend & (p != 0),
    )
    counters = [m.sum(1) for m in masks]
    err = np.abs(truth - pred)
    at_turn = t != 0
    true_abs = np.abs(truth)
    counters.extend(
        (
            err.sum(1),
            np.full(len(truth), truth.shape[1]),
            (0.5 * (err[:, :-1] + err[:, 1:]) * at_turn).sum(1),
            (0.5 * (true_abs[:, :-1] + true_abs[:, 1:]) * at_turn).sum(1),
        )
    )
    rows = np.stack(counters, axis=1)
    return np.stack([rows[blocks == b].sum(0) for b in np.unique(blocks)])


def macro(a):
    return a[..., 4] / np.maximum(a[..., 0] + a[..., 2], 1) + a[..., 5] / np.maximum(
        a[..., 1] + a[..., 3], 1
    )


def amplitude(a):
    return 1 - a[..., 12] / np.maximum(a[..., 13], 1e-20)


def metrics(blocks):
    a = blocks.sum(0)

    def ratio(i, j):
        return float(a[i] / a[j]) if a[j] else None

    return {
        "true_peak": int(a[0]),
        "true_valley": int(a[1]),
        "called_peak": int(a[2]),
        "called_valley": int(a[3]),
        "hit_peak": int(a[4]),
        "hit_valley": int(a[5]),
        "peak_recall": ratio(4, 0),
        "valley_recall": ratio(5, 1),
        "peak_precision": ratio(4, 2),
        "valley_precision": ratio(5, 3),
        "flat_false": ratio(8, 6),
        "trend_false": ratio(9, 7),
        "macro_f1": float(macro(a)),
        "edge_mae_log_bp": ratio(10, 11),
        "turn_leg_mae_log_bp": float(a[12] / max(1, a[0] + a[1])),
        "zero_turn_leg_mae_log_bp": float(a[13] / max(1, a[0] + a[1])),
        "turn_amplitude_skill": float(amplitude(a)),
    }


def direction_pass(m):
    for key in ("peak_recall", "valley_recall", "peak_precision", "valley_precision"):
        if (
            m[key] is None
            or m[key] < CONFIG["recall" if key.endswith("recall") else "precision"]
        ):
            return False
    return all(
        m[k] is not None and m[k] <= CONFIG["false_rate"]
        for k in ("flat_false", "trend_false")
    )


def comparison(a, b, resample):
    ar, br = resample @ a, resample @ b
    lo, hi = np.quantile(macro(ar) - macro(br), [0.025, 0.975])
    al, ah = np.quantile(amplitude(ar) - amplitude(br), [0.025, 0.975])
    return {
        "macro_f1_difference": float(macro(a.sum(0)) - macro(b.sum(0))),
        "lower95": float(lo),
        "upper95": float(hi),
        "amplitude_skill_difference": float(amplitude(a.sum(0)) - amplitude(b.sum(0))),
        "amplitude_lower95": float(al),
        "amplitude_upper95": float(ah),
    }


def strong(c, cutoff):
    return c["macro_f1_difference"] >= cutoff and c["lower95"] > 0


def paired_hits(truth, a, b):
    t, _ = turns(truth)
    p, _ = turns(a)
    q, _ = turns(b)
    out = {}
    for label, sign in (("peak", 1), ("valley", -1)):
        mask = t == sign
        x, y = p[mask] == sign, q[mask] == sign
        out[label] = {
            "both": int((x & y).sum()),
            "upstream_only": int((x & ~y).sum()),
            "downstream_only": int((~x & y).sum()),
            "neither": int((~x & ~y).sum()),
        }
    return out


def seed_verdict(stages, transitions, controls_ok):
    if not controls_ok:
        return "control_inconclusive"
    flags = [stages[k]["readable"] for k in STAGES]
    if all(flags):
        return "all_readable"
    first = flags.index(False)
    if any(flags[first + 1 :]):
        return "nonmonotone"
    if not first:
        return "no_reliable_local_read"
    pair = STAGES[first - 1] + "_to_" + STAGES[first]
    return pair if transitions[pair]["supported_drop"] else "boundary_inconclusive"


def assess(truth, direct, wrong, blocks, oracle_error):
    groups = len(np.unique(blocks))
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    resample = rng.multinomial(
        groups, np.full(groups, 1 / groups), size=CONFIG["draws"]
    )
    stages, tables = {}, {}
    for name in ("packed", *STAGES):
        a = block_counts(truth, direct[name], blocks)
        b = block_counts(truth, wrong[name], blocks)
        m = metrics(a)
        c = comparison(a, b, resample)
        direction = direction_pass(m)
        magnitude = m["turn_amplitude_skill"] >= CONFIG["amplitude_gain"]
        stages[name] = {
            "correct": m,
            "wrong_history": metrics(b),
            "vs_wrong": c,
            "directions_pass": direction,
            "amplitudes_pass": magnitude,
            "absolute": direction and magnitude,
            "readable": direction and magnitude and strong(c, CONFIG["donor_gain"]),
        }
        tables[name] = a
    transitions = {}
    for a, b in zip(STAGES, STAGES[1:]):
        c = comparison(tables[a], tables[b], resample)
        direction_drop = not stages[b]["directions_pass"] and strong(
            c, CONFIG["stage_drop"]
        )
        magnitude_drop = (
            not stages[b]["amplitudes_pass"]
            and c["amplitude_skill_difference"] >= CONFIG["stage_drop"]
            and c["amplitude_lower95"] > 0
        )
        transitions[a + "_to_" + b] = {
            "comparison": c,
            "same_centers": paired_hits(truth, direct[a], direct[b]),
            "direction_drop": direction_drop,
            "amplitude_drop": magnitude_drop,
            "supported_drop": stages[a]["readable"]
            and (direction_drop or magnitude_drop),
        }
    control = stages["packed"]
    m = control["correct"]
    support = (
        len(truth) == CONFIG["expected_windows"]
        and groups == CONFIG["expected_blocks"]
        and m["true_peak"] == CONFIG["peak_count"]
        and m["true_valley"] == CONFIG["valley_count"]
    )
    if not support:
        raise ValueError("Parent primary panel or turning convention changed")
    ok = (
        oracle_error < 0.001
        and control["readable"]
        and m["macro_f1"] >= CONFIG["packed_control_f1"]
    )
    return {
        "windows": len(truth),
        "market_blocks": groups,
        "input_oracle_max_error_log_bp": oracle_error,
        "controls_ok": ok,
        "stages": stages,
        "transitions": transitions,
        "verdict": seed_verdict(stages, transitions, ok),
    }
