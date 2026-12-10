"""Replay one native candle and the direction of the loss on decoded price levels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from verify import EXPERIMENT, arrays, load_package

sys.path.insert(0, str(EXPERIMENT))
from src.common import DESIGN, EVALUATION  # noqa: E402
from src.loss import per_window  # noqa: E402
from src.prices import price_inputs, targets, turning_edges  # noqa: E402


def descent_directions(truth, prediction, scales, dtype):
    # Only the exported continuous outputs are variables. No neural weights are loaded.
    observed = torch.tensor(targets(truth), dtype=dtype)
    predicted = torch.tensor(targets(prediction), dtype=dtype, requires_grad=True)
    mask = torch.tensor(turning_edges(truth[..., 3]))
    parts = per_window(predicted, observed, mask, torch.tensor(scales, dtype=dtype))
    window_losses = parts @ torch.tensor(DESIGN["loss_weights"], dtype=dtype)
    gradient = torch.autograd.grad(window_losses.sum(), predicted)[0]
    direction = -gradient[..., 0].detach().numpy()
    direction[:, 0] = 0  # The first level equals the first body, which is held fixed.
    return direction


def analytic_descent(truth, prediction, scales):
    observed, predicted = targets(truth)[..., 0], targets(prediction)[..., 0]
    true_legs, pred_legs = np.diff(observed), np.diff(predicted)
    loss_path, _, loss_legs = DESIGN["loss_weights"]
    turn_share, margin_share = DESIGN["turn_edge_share"], DESIGN["turn_margin_share"]
    mask = turning_edges(truth[..., 3])
    n_turn, n_other = (
        mask.sum(axis=1, keepdims=True),
        (~mask).sum(axis=1, keepdims=True),
    )
    wt = np.where(n_other == 0, 1.0, turn_share) / np.maximum(n_turn, 1)
    wo = np.where(n_turn == 0, 1.0, 1 - turn_share) / np.maximum(n_other, 1)
    huber = np.clip((pred_legs - true_legs) / scales[4], -1, 1) / scales[4]
    sign = np.sign(true_legs)
    margin = (abs(true_legs) + EVALUATION["turn_deadband_log_bp"]) / 2
    hinge = -sign * (sign * pred_legs < margin) / scales[4]
    d_leg = loss_legs * np.where(
        mask, wt * ((1 - margin_share) * huber + margin_share * hinge), wo * huber
    )
    d_level = loss_path * np.clip((predicted - observed) / scales[0], -1, 1)
    d_level /= scales[0] * observed.shape[1]
    d_level[:, :-1] -= d_leg
    d_level[:, 1:] += d_leg
    d_level[:, 0] = 0
    return -d_level


def turn_counts(truth, prediction, direction):
    # Zero-based positions 255..446 are native lags 256..65, inclusive.
    def legs(closes):
        band = np.exp(EVALUATION["turn_deadband_log_bp"] / 1e4)
        a, b = closes[:, :-1], closes[:, 1:]
        return (b > a * band).astype(np.int8) - (b < a / band).astype(np.int8)

    true_leg = legs(truth[..., 3])
    pred_leg = legs(prediction[..., 3])
    delta_leg = np.diff(direction)
    left, right = slice(254, 446), slice(255, 447)
    result = {}
    for label, sign in (("peak", 1), ("valley", -1)):
        true_turn = (true_leg[:, left] == sign) & (true_leg[:, right] == -sign)
        hit = (pred_leg[:, left] == sign) & (pred_leg[:, right] == -sign)
        improving = (sign * delta_leg[:, left] > 0) & (sign * delta_leg[:, right] < 0)
        result[label] = {
            "observed": int(true_turn.sum()),
            "hits_before_any_change": int((true_turn & hit).sum()),
            "both_legs_pushed_in_true_directions": int((true_turn & improving).sum()),
        }
    return result


def example(z, meta):
    row, i = meta["panel_row"], meta["position_1based"] - 1
    real, predicted = z["true"][row : row + 1], z["state"][row : row + 1]
    np.testing.assert_array_equal(real[0, i], meta["true"])
    assert z["contract"][row] == meta["contract"] and 511 - i == meta["lag"]
    x = price_inputs(real, z["time"][row : row + 1], [1])
    answer = {"input_six": x[0, i].tolist(), "first_open": float(real[0, 0, 0])}
    for label, q in (("observed", real), ("decoded", predicted)):
        close = q[0, i - 1 : i + 2, 3]
        answer[label] = {
            "ohlc": q[0, i].tolist(),
            "close_triplet": close.tolist(),
            "two_legs_log_bp": (1e4 * np.log(close[1:] / close[:-1])).tolist(),
            "four_fields_log_bp": targets(q)[0, i].tolist(),
        }
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = Path(__file__).resolve().parent
    meta = json.loads((report / "audit.json").read_text())[
        "prespecified_one_minute_example"
    ]
    scales = json.loads((EXPERIMENT / "configs/scales.json").read_text())[
        "scales_log_bp"
    ]
    inner, _, info = load_package(args.archive)
    result = {
        "archive_sha256": info["outer_sha256"],
        "release_commit": info["release_identity"]["release_commit"],
        "lag_centers": [65, 256],
        "example": {
            key: meta[key]
            for key in ("contract", "panel_row", "position_1based", "lag", "shanghai")
        },
        "seeds": {},
    }
    for seed in DESIGN["seeds"]:
        z = arrays(inner, seed, 1)
        keep = z["whole_block"]
        real, pred = z["true"][keep], z["state"][keep]
        double = descent_directions(real, pred, scales, torch.float64)
        analytic = analytic_descent(real, pred, scales)
        np.testing.assert_allclose(double, analytic, atol=1e-14, rtol=1e-12)
        counts = turn_counts(real, pred, double)
        assert counts == turn_counts(
            real, pred, descent_directions(real, pred, scales, torch.float32)
        )
        result["seeds"][str(seed)] = {
            "paired_windows": len(real),
            "market_blocks": len(np.unique(z["market_block"][keep])),
            "turns": counts,
            "example": example(z, meta),
            "maximum_analytic_derivative_discrepancy": float(
                abs(analytic - double).max()
            ),
        }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
