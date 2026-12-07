"""Compare two frozen reading interfaces on identical chronological addresses."""

import numpy as np
import torch

from .common import DESIGN, EVALUATION
from .model import scalar_key
from .turns import turn_profile

FIELDS = ("body", "upper_wick", "lower_wick", "close_return", "volume", "oi_change")
PRICE_FIELDS = FIELDS[:4]
NO_CENTER = -9


def price_fields(ohlc):
    """Four comparable fields in simple basis points, for either observed or drawn OHLC."""
    op, high, low, close = np.moveaxis(ohlc, -1, 0)
    previous = np.roll(close, 1, axis=-1)
    changes = 10000 * (close - previous) / previous
    changes[..., 0] = np.nan
    return np.stack(
        (
            10000 * (close - op) / op,
            10000 * (high - np.maximum(op, close)) / op,
            10000 * (np.minimum(op, close) - low) / op,
            changes,
        ),
        axis=-1,
    )


def physical_fields(raw, valid):
    price = price_fields(raw[..., :4])
    activity = np.stack((raw[..., 4], raw[..., 6] - raw[..., 5]), -1)
    return np.where(valid, np.concatenate((price, activity), -1), np.nan)


def grid_for(field, segments):
    positive = np.unique(
        np.concatenate(
            [np.arange(start, end + step, step) for start, end, step in segments]
        )
    )
    if field in (0, 3):
        return np.r_[-positive[:0:-1], positive]
    return positive


def close_directions_from_bp(bp):
    # Same inclusive log-return band as the parent's direct price comparisons.
    eps = 1e-4 * EVALUATION["turn_deadband_log_bp"]
    return (bp > 10000 * np.expm1(eps)).to(torch.int8) - (
        bp < 10000 * np.expm1(-eps)
    ).to(torch.int8)


def price_turns(ohlc):
    tags = []
    for row in ohlc:
        peak, valley, centers, _ = turn_profile(
            row[:, 3], EVALUATION["turn_deadband_log_bp"]
        )
        tags.append(
            np.where(centers, peak.astype(np.int8) - valley.astype(np.int8), NO_CENTER)
        )
    return np.array(tags, dtype=np.int8)


def path_diagnostics(truth, drawn):
    """Factor the single-anchor level error into inherited drift and this bar's own return error."""
    close_error = 10000 * np.log(drawn[..., 3] / truth[..., 3])
    before = np.zeros_like(close_error)
    before[:, 1:] = close_error[:, :-1]
    # Truth is used only *after* scoring, for this counterfactual chart.
    reanchored = drawn * np.exp(-before[..., None] * 1e-4)
    return {
        "prior_drift_log_bp": before,
        "local_close_error_log_bp": close_error - before,
        "close_error_log_bp": close_error,
        "diagnostic_reanchored_ohlc": reanchored,
    }


def top_credit(scores, positive, valid):
    masked = scores.masked_fill(~valid[:, None, :], -torch.inf)
    top = (masked == masked.amax(-1, keepdim=True)) & valid[:, None, :]
    n_top = top.sum(-1)
    hit = (positive & top).sum(-1) / n_top.clamp_min(1)
    return masked, top, n_top, hit


def sign_probabilities(scores, candidate_values):
    p = scores.softmax(-1)
    signs = close_directions_from_bp(candidate_values)
    return torch.stack(
        [(p * (signs == sign)[:, None, :]).sum(-1) for sign in (-1, 0, 1)], -1
    )


def turn_probabilities(legs):
    """Leg row i is C[i]/C[i-1]. Center i uses leg i and leg i+1."""
    peak = legs[:, 1:-1, 2] * legs[:, 2:, 0]
    valley = legs[:, 1:-1, 0] * legs[:, 2:, 2]
    result = np.full((*legs.shape[:2], 3), np.nan, dtype="f4")
    result[:, 1:-1] = np.stack((np.maximum(0, 1 - peak - valley), peak, valley), -1)
    return result


def probability_calls(probabilities):
    other, peak, valley = np.moveaxis(probabilities, -1, 0)
    tag = np.where(
        (peak > other) & (peak > valley),
        1,
        np.where((valley > other) & (valley > peak), -1, 0),
    )
    return np.where(np.isfinite(other), tag, NO_CENTER).astype("i1")


@torch.inference_mode()
def read_fields(model, z, wrong_z, features, observed, blind, grid_segments):
    """The two queries get the same target-window field menu. The independent grid never receives it."""
    n, length, num_fields = observed.shape
    result = {
        k: np.full(
            (n, length, num_fields), np.nan, "f8" if k == "retrieved_top_mean" else "f4"
        )
        for k in (
            "retrieved_top_mean",
            "hit",
            "chance",
            "mode_hit",
            "best_rank",
            "top_count",
            "equivalent_count",
            "wrong_state_hit",
        )
    }
    for k in (
        "reader_menu_hit",
        "grid_bp",
        "grid_top_count",
        "grid_oracle_error_bp",
        "grid_in_range",
        "wrong_state_grid_bp",
    ):
        result[k] = np.full((n, length, 4), np.nan, "f4")
    legs = np.full((n, length, 3), np.nan, "f4")
    wrong_legs = np.full_like(legs, np.nan)
    device = z.device
    physical = torch.as_tensor(observed, device=device)
    blind = torch.as_tensor(blind, device=device)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        query = model.queries(z, length)
        wrong_query = model.queries(wrong_z, length)
        for field in range(num_fields):
            first = int(field == 3)
            rows = slice(first, None)
            valid = features["valid"][:, rows, field]
            ids = features["ids"][:, rows, field]
            positive = (ids[:, :, None] == ids[:, None, :]) & valid[:, None, :]
            keys = scalar_key(features["keys"][:, rows, field], model.width)
            values = physical[:, rows, field].nan_to_num()

            def logits(q, keys):
                return (
                    torch.bmm(q[:, rows, field], keys.transpose(1, 2)).float()
                    / DESIGN["temperature"]
                )

            def put(key, value):
                dtype = (
                    torch.float64 if result[key].dtype == np.float64 else torch.float32
                )
                result[key][:, rows, field] = (
                    value.to(dtype).masked_fill(~valid, torch.nan).cpu().numpy()
                )

            scores, top, top_count, hit = top_credit(
                logits(query, keys), positive, valid
            )
            put("hit", hit)
            counts = positive.sum(-1)
            put("equivalent_count", counts)
            put("chance", counts / valid.sum(-1, keepdim=True).clamp_min(1))
            modal = (
                counts == counts.masked_fill(~valid, 0).amax(-1, keepdim=True)
            ) & valid
            put("mode_hit", modal * counts / modal.sum(-1, keepdim=True).clamp_min(1))
            put("top_count", top_count)
            put(
                "retrieved_top_mean",
                (top * values[:, None, :]).sum(-1) / top_count.clamp_min(1),
            )
            best_true = scores.masked_fill(~positive, -torch.inf).amax(-1, keepdim=True)
            put("best_rank", 1 + (scores > best_true).sum(-1))
            wrong_scores, _, _, wrong_hit = top_credit(
                logits(wrong_query, keys), positive, valid
            )
            put("wrong_state_hit", wrong_hit)
            if field == 3:
                legs[:, rows] = sign_probabilities(scores, values).cpu().numpy()
                wrong_legs[:, rows] = (
                    sign_probabilities(wrong_scores, values).cpu().numpy()
                )
            if field >= 4:
                continue
            difference = (blind[:, rows, field, None] - values[:, None, :]).abs()
            put("reader_menu_hit", top_credit(-difference, positive, valid)[-1])
            grid = grid_for(field, grid_segments)
            grid_values = torch.as_tensor(grid, device=device)
            # Scalar keys in the training objective use asinh(1000 * simple return).
            encoded = torch.as_tensor(
                np.arcsinh(0.1 * grid).astype("f4"), device=device
            )
            grid_keys = scalar_key(encoded, model.width)[None].expand(n, -1, -1)
            for label, q in (("grid_bp", query), ("wrong_state_grid_bp", wrong_query)):
                ranks = logits(q, grid_keys)
                winners = ranks == ranks.amax(-1, keepdim=True)
                # Choose an actual grid point. Ties go to the smallest magnitude, then smaller value.
                index = (
                    grid_values.abs()
                    .expand_as(ranks)
                    .masked_fill(~winners, torch.inf)
                    .argmin(-1)
                )
                put(label, grid_values[index])
                if label == "grid_bp":
                    put("grid_top_count", winners.sum(-1))
            put("grid_in_range", (values >= grid[0]) & (values <= grid[-1]))
            put(
                "grid_oracle_error_bp", (values[..., None] - grid_values).abs().amin(-1)
            )
    result["retrieval_turn_probability"] = turn_probabilities(legs)
    result["retrieval_turn"] = probability_calls(result["retrieval_turn_probability"])
    result["wrong_retrieval_turn"] = probability_calls(turn_probabilities(wrong_legs))
    return result
