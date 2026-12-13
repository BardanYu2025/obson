"""Physical reconstruction scores from reconstructed OHLC only, by native lag and market block."""

import numpy as np

from .common import DESIGN, EVALUATION
from .data import AGES

PRICE = ("open", "high", "low", "close")
TURN_COUNT = (
    "peak",
    "valley",
    "called_peak",
    "called_valley",
    "hit_peak",
    "hit_valley",
    "other",
    "false_other",
    "flat",
    "false_flat",
    "trend",
    "false_trend",
)
COUNT = (
    "n",
    *TURN_COUNT,
    *("strict_" + k for k in TURN_COUNT),
    "four",
    "joint_turn_four",
    "long_upper",
    "long_lower",
    "miss_upper",
    "miss_lower",
    "zero_upper",
    "zero_lower",
    "false_upper",
    "false_lower",
)


def wick_lengths(prices):
    o, h, low, c = prices.T
    return (h - np.maximum(o, c)) / o * 1e4, (np.minimum(o, c) - low) / o * 1e4


def directions(close, deadband_log_bp):
    c = np.asarray(close, dtype=np.float64)
    # Compare prices directly. At zero the bounds are the original previous close.
    previous, current = c[:-1], c[1:]
    band = deadband_log_bp * 1e-4
    return (current > previous * np.exp(band)).astype(np.int8) - (
        current < previous * np.exp(-band)
    ).astype(np.int8)


def turn_profile(c, deadband_log_bp):
    diff = directions(c, deadband_log_bp)
    valid = np.ones(len(c), dtype=bool)
    valid[[0, -1]] = False
    peak = np.r_[False, (diff[:-1] > 0) & (diff[1:] < 0), False]
    valley = np.r_[False, (diff[:-1] < 0) & (diff[1:] > 0), False]
    flat = np.r_[False, (diff[:-1] == 0) | (diff[1:] == 0), False]
    return peak, valley, valid, flat


def turn_events(true_close, pred_close, deadband_log_bp):
    peak, valley, centers, flat = turn_profile(true_close, deadband_log_bp)
    pp, pv, _, _ = turn_profile(pred_close, deadband_log_bp)
    other = centers & ~peak & ~valley
    trend = other & ~flat
    called = pp | pv
    return (
        peak,
        valley,
        pp,
        pv,
        peak & pp,
        valley & pv,
        other,
        other & called,
        flat,
        flat & called,
        trend,
        trend & called,
    )


def score(true, pred):
    u, low = wick_lengths(true)
    pu, pl = wick_lengths(pred)
    error = np.abs(pred - true) / true * 1e4
    tc, pc = true[:, 3], pred[:, 3]
    event = [
        np.ones(len(u), bool),
        *turn_events(tc, pc, EVALUATION["turn_deadband_log_bp"]),
        *turn_events(tc, pc, 0.0),
        error.max(1) <= DESIGN["ohlc_hit_bp"],
        (error.max(1) <= DESIGN["ohlc_hit_bp"])
        & np.logical_or(*turn_events(tc, pc, EVALUATION["turn_deadband_log_bp"])[4:6]),
        u >= 3,
        low >= 3,
        (u >= 3) & (pu < 1.5),
        (low >= 3) & (pl < 1.5),
        u < 1e-9,
        low < 1e-9,
        (u < 1e-9) & (pu >= 1),
        (low < 1e-9) & (pl >= 1),
    ]
    body = (true[:, 3] / true[:, 0] - 1) * 1e4
    pred_body = (pred[:, 3] / pred[:, 0] - 1) * 1e4
    return_error = np.r_[
        0.0, abs(pred[1:, 3] / pred[:-1, 3] - true[1:, 3] / true[:-1, 3]) * 1e4
    ]
    near = np.abs(body) <= 1
    signed_close = (pred[:, 3] / true[:, 3] - 1) * 1e4
    basis = np.column_stack(
        [
            *event,
            *error.T,
            abs(pu - u),
            abs(pl - low),
            np.abs(body - pred_body),
            return_error,
            np.arange(len(u)) > 0,
            signed_close,
            near & (u >= 3),
            near & (low >= 3),
            (near & (u >= 3)) * abs(pu - u),
            (near & (low >= 3)) * abs(pl - low),
        ]
    )
    return np.stack([basis[len(u) - 1 - hi : len(u) - lo].sum(0) for lo, hi in AGES])


NAMES = (
    *COUNT,
    *(k + "_error" for k in PRICE),
    "upper_error",
    "lower_error",
    "body_error",
    "return_error",
    "valid_return",
    "signed_close_drift",
    "small_body_long_upper",
    "small_body_long_lower",
    "upper_challenge_error",
    "lower_challenge_error",
)


def metrics(totals):
    d = dict(zip(NAMES, map(float, totals)))
    if d["n"] == 0:
        return {}

    def ratio(a, b):
        return d[a] / d[b] if d[b] else None

    out = {k: int(d[k]) for k in COUNT if not k.startswith("strict_")}
    for k in ("open", "high", "low", "close", "upper", "lower"):
        out[k + "_mae_bp"] = d[k + "_error"] / d["n"]
    out["price_mae_bp"] = sum(out[k + "_mae_bp"] for k in PRICE) / 4
    for prefix in ("", "strict_"):
        turns = {k: int(d[prefix + k]) for k in TURN_COUNT}
        for label in ("peak", "valley"):
            hit = prefix + "hit_" + label
            turns[label + "_recall"] = ratio(hit, prefix + label)
            turns[label + "_precision"] = ratio(hit, prefix + "called_" + label)
        for k in ("flat", "trend", "other"):
            turns[k + "_false_rate"] = ratio(prefix + "false_" + k, prefix + k)
        if prefix:
            out["strict_quote_order"] = turns
        else:
            out.update(turns)
    out["four_hit_rate"] = ratio("four", "n")
    out["relative_body_mae_bp"] = ratio("body_error", "n")
    out["relative_return_mae_bp"] = ratio("return_error", "valid_return")
    out["mean_signed_close_drift_bp"] = ratio("signed_close_drift", "n")
    for k in ("upper", "lower"):
        out[k + "_long_miss_rate"] = ratio("miss_" + k, "long_" + k)
        out[k + "_zero_false_rate"] = ratio("false_" + k, "zero_" + k)
        out["small_body_long_" + k] = int(d["small_body_long_" + k])
        out[k + "_challenge_mae_bp"] = ratio(
            k + "_challenge_error", "small_body_long_" + k
        )
    return out


def decision(scores, blocks, inside, match, band):
    # The target and its matched donor must both fit in the same period-specific market block.
    valid = np.asarray(inside) & (np.asarray(match) >= 0)
    unique = np.unique(blocks[valid])
    counts = (
        {
            k: np.stack([v[valid & (blocks == t), band].sum(0) for t in unique])
            for k, v in scores.items()
        }
        if len(unique)
        else {}
    )
    result = {
        "market_blocks": len(unique),
        "matched_windows": int(valid.sum()),
        "status": "insufficient_support",
    }
    if len(unique) < DESIGN["min_blocks"]:
        return result
    totals = counts["state"].sum(0)
    m = metrics(totals)
    rng = np.random.default_rng(704)
    draws = rng.integers(len(unique), size=(DESIGN["bootstrap_draws"], len(unique)))
    idx = [NAMES.index(k + "_error") for k in PRICE]
    comparisons = {}
    for k in ("dct", "flat", "shuffle"):
        ref = counts[k][:, idx].sum(1)
        ours = counts["state"][:, idx].sum(1)
        base = ref[draws].sum(1)
        gains = 1 - ours[draws].sum(1) / np.maximum(base, 1e-12)
        comparisons[k] = {
            "gain": float(1 - ours.sum() / max(ref.sum(), 1e-12)),
            "lower95": float(np.quantile(gains, 0.025)),
        }
    price_ok = all(
        x["gain"] >= DESIGN["price_gain"] and x["lower95"] > 0
        for x in comparisons.values()
    )
    price_ok &= max(m[k + "_mae_bp"] for k in PRICE) <= DESIGN["price_mae_bp"]
    wick_ok = all(m[k + "_mae_bp"] <= DESIGN["wick_mae_bp"] for k in ("upper", "lower"))
    ref_wicks = {k: metrics(counts[k].sum(0)) for k in ("zero_wicks", "typical_wicks")}
    wick_ok &= all(
        m[k + "_mae_bp"] <= ref[k + "_mae_bp"]
        for ref in ref_wicks.values()
        for k in ("upper", "lower")
    )
    other_states = [metrics(counts[k].sum(0)) for k in ("dct", "shuffle")]
    wick_ok &= all(
        m[k + "_mae_bp"] < ref[k + "_mae_bp"]
        for ref in other_states
        for k in ("upper", "lower")
    )
    supported = all(
        m[k] >= DESIGN["min_centers_each_class"] for k in ("peak", "valley")
    )
    turn_ok = supported and all(
        (m[k + "_precision"] or 0) >= DESIGN["turn_precision"]
        and (m[k + "_recall"] or 0) >= DESIGN["turn_recall"]
        for k in ("peak", "valley")
    )
    turn_ok = bool(
        turn_ok
        and all(
            m[k + "_false_rate"] is not None
            and m[k + "_false_rate"] <= DESIGN["max_false_rate"]
            for k in ("flat", "trend")
        )
    )
    turn_ok &= all(
        (m[k + "_recall"] or 0) > (ref[k + "_recall"] or 0)
        and (m[k + "_precision"] or 0) >= (ref[k + "_precision"] or 0)
        for ref in other_states
        for k in ("peak", "valley")
    )
    result.update(
        comparisons=comparisons,
        metrics=m,
        price=bool(price_ok),
        wicks=bool(wick_ok),
        turn_available=supported,
        turn=turn_ok,
        status="scored",
    )
    return result
