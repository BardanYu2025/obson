"""Final paired, complete-panel decision. Relative evidence and use gates are distinct."""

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


def block_metrics(price, truth, wall, weeks, tick):
    """The middle minute counts only when both legs are continuous and inside the same block."""
    linked = np.diff(wall, axis=1) == 1
    t = np.sign(np.diff(truth[:, :, 3], axis=1)) * linked
    p = np.sign(np.diff(price[:, :, 3], axis=1)) * linked
    true_turn = t[:, :-1] * t[:, 1:] < 0
    call = p[:, :-1] * p[:, 1:] < 0
    hit = true_turn & call & (t[:, 1:] == p[:, 1:])
    left = np.arange(62)
    inner = left // 16 == (left + 2) // 16
    within_tick = (np.abs(price - truth) <= tick[:, None, None]).all(2)[:, 1:-1]
    pred_legs = np.abs(np.diff(price[:, :, 3], axis=1)) / tick[:, None]
    true_legs = np.abs(np.diff(truth[:, :, 3], axis=1)) / tick[:, None]
    result = {}
    for name, mask in (("interior", inner), ("seam", ~inner)):
        n, called, hits = (int(v[:, mask].sum()) for v in (true_turn, call, hit))
        if not n:
            raise ValueError("No true turns in " + name)
        chosen = hit & mask
        predicted = [side[chosen] for side in (pred_legs[:, :-1], pred_legs[:, 1:])]
        actual = [side[chosen] for side in (true_legs[:, :-1], true_legs[:, 1:])]
        result[name] = {
            "price_at_turn": {
                "center_four_hits": int((chosen & within_tick).sum()),
                "hits_with_either_leg_below_half_tick": int(
                    ((predicted[0] < 0.5) | (predicted[1] < 0.5)).sum()
                ),
                "predicted_leg_median_ticks_on_hits": [
                    float(np.median(v)) for v in predicted
                ]
                if hits
                else [None, None],
                "true_leg_median_ticks_on_hits": [float(np.median(v)) for v in actual]
                if hits
                else [None, None],
            },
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
