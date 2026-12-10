"""Paired response to a different history, and an output-space check of the frozen loss."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verify import EXPERIMENT, arrays, dct_control, load_package, objective_on_quotes

# Zero-based centers 255..446 are native lags 256..65. Include both adjacent legs.
PRIMARY = slice(254, 448)


def minutes(prices):
    return np.diff(np.log(prices[:, PRIMARY, 3]), axis=1) * 1e4


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def response(actual, predicted):
    return {
        "input_rms_log_bp": rms(actual),
        "output_rms_log_bp": rms(predicted),
        "rms_ratio": rms(predicted) / rms(actual),
        "pooled_uncentered_cosine": float(
            np.mean(actual * predicted) / (rms(actual) * rms(predicted))
        ),
    }


def verified_histories(cache, archive_identity, z, keep):
    raw_catalog = (cache / "catalog.json").read_bytes()
    assert hashlib.sha256(raw_catalog).hexdigest() == archive_identity["catalog"]
    catalog = json.loads(raw_catalog)
    with (cache / "bars.bin").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == catalog["bars_sha256"]
    bars = np.memmap(
        cache / "bars.bin", dtype=[("time", "<i4"), ("value", "<f8", 7)], mode="r"
    )
    block_minutes = (
        json.loads((EXPERIMENT / "configs/evaluation.json").read_text())[
            "market_block_days"
        ]["1"]
        * 1440
    )
    donor_prices = []
    for i in np.flatnonzero(keep):
        views = []
        for key in ("addresses", "match"):
            run, offset = z[key][i]
            assert run >= 0
            product, contract, period, split, start, length = catalog["runs"][run]
            assert (contract, product, period, split) == (
                z["contract"][i],
                z["product"][i],
                1,
                "development",
            )
            assert 0 <= offset <= length - 512
            view = bars[start + offset : start + offset + 512]
            assert np.all(
                view["time"][[0, -1]] // block_minutes == z["market_block"][i]
            )
            views.append(view)
        real, donor = views
        assert (
            real["time"][-1] < donor["time"][0] or donor["time"][-1] < real["time"][0]
        )
        np.testing.assert_array_equal(real["value"][:, :4], z["true"][i])
        donor_prices.append(donor["value"][:, :4])
    return np.stack(donor_prices)


def ripple(control):
    # Remove the straight chord between the ends of each original eight-bar DCT block.
    b = (1e4 * np.log(control[..., 3] / control[:, :1, 0])).reshape(-1, 64, 8)
    high = b - np.linspace(b[:, :, 0], b[:, :, -1], 8, axis=-1)
    np.testing.assert_allclose(high[:, :, [0, -1]], 0, atol=1e-10)
    return high.reshape(-1, 512)


def loss_check(truth, prediction, control, blocks):
    delta = 0.10 * ripple(control)
    predictions = {
        "as_trained": prediction,
        "positive_ripple": prediction * np.exp(delta[..., None] / 1e4),
        "negative_ripple": prediction * np.exp(-delta[..., None] / 1e4),
    }
    for p in predictions.values():
        np.testing.assert_allclose(p[:, ::8], prediction[:, ::8], rtol=1e-12)
        np.testing.assert_allclose(p[:, 7::8], prediction[:, 7::8], rtol=1e-12)
    scores = objective_on_quotes(truth, predictions, 0.5)
    for value in scores.values():
        np.testing.assert_allclose(
            value["shape"], scores["as_trained"]["shape"], rtol=1e-12
        )
    wins = 0
    for b in np.unique(blocks):
        use = blocks == b
        local = objective_on_quotes(
            truth[use], {k: v[use] for k, v in predictions.items()}, 0.5
        )
        wins += (
            local["positive_ripple"]["edges"]
            < local["as_trained"]["edges"]
            < local["negative_ripple"]["edges"]
        )
    return {
        "change_applied_to_adjacent_moves_rms_log_bp": rms(np.diff(delta, axis=1)),
        "objective_on_all_512_bars": scores,
        "blocks_with_ordered_edge_losses": int(wins),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    inner, _, info = load_package(args.archive)
    first = arrays(inner, 42, 1)
    keep = first["whole_block"]
    truth, control = first["true"][keep], first["dct"][keep]
    donor = verified_histories(args.cache, info["release_identity"], first, keep)
    actual_delta = minutes(truth) - minutes(donor)
    np.testing.assert_allclose(dct_control(truth), control, rtol=1e-12, atol=0)
    dct_delta = minutes(control) - minutes(dct_control(donor))
    blocks = first["market_block"][keep]
    result = {
        "archive_sha256": info["outer_sha256"],
        "period": 1,
        "lag_centers": [65, 256],
        "paired_windows": len(truth),
        "market_blocks": len(np.unique(blocks)),
        "paired_move_positions": actual_delta.size,
        "dct": response(actual_delta, dct_delta),
        "seeds": {},
    }
    for seed in (42, 43):
        z = first if seed == 42 else arrays(inner, seed, 1)
        for k in (
            "addresses",
            "match",
            "whole_block",
            "true",
            "time",
            "market_block",
            "dct",
        ):
            np.testing.assert_array_equal(z[k], first[k])
        delta = minutes(z["state"][keep]) - minutes(z["shuffle"][keep])
        block_ratios = [
            rms(delta[blocks == b]) / rms(actual_delta[blocks == b])
            for b in np.unique(blocks)
        ]
        result["seeds"][str(seed)] = {
            "response": response(actual_delta, delta),
            "block_rms_ratio_range": [min(block_ratios), max(block_ratios)],
            "loss_probe": loss_check(truth, z["state"][keep], control, blocks),
        }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
