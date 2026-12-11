"""Independent arithmetic audit. No model, optimizer or neural execution.

Run from the repository with .venv/bin/python; reads the approved cache only.
Reference equations below use NumPy, not the implementation's target/loss helpers.
"""

import argparse
import bisect
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.budget import choose_plan  # noqa: E402
from src.common import DESIGN, release, sha  # noqa: E402
from src.data import Market, exposure_digest  # noqa: E402
from src.loss import per_window  # noqa: E402
from src.prices import (  # noqa: E402
    batch,
    local_features,
    physical_fields,
    quotes,
    turning_edges,
)


def feature_reference(fields):
    p, b, u, d = np.moveaxis(fields.astype("f8"), -1, 0) / 10000
    g = np.concatenate((np.zeros_like(b[:, :1]), np.diff(p) - b[:, 1:]), axis=1)
    return np.arcsinh(
        1000
        * np.stack(
            (
                np.expm1(b),
                np.exp(np.maximum(b, 0)) * np.expm1(u),
                np.exp(np.minimum(b, 0)) * (-np.expm1(-d)),
                np.expm1(g),
            ),
            axis=-1,
        )
    )


def huber(x):
    a = np.abs(x)
    return np.where(a < 1, x * x / 2, a - 0.5)


def loss_reference(pred, target, features, mask, scales, fscale):
    error = huber((feature_reference(pred) - features.astype("f8")) / fscale)
    local = (
        error[..., 0].mean(1)
        + error[..., 1].mean(1)
        + error[..., 2].mean(1)
        + error[:, 1:, 3].mean(1)
    ) / 4
    path = huber((pred[..., 0].astype("f8") - target[..., 0]) / scales[0]).mean(1)
    delta = np.diff(pred[..., 0].astype("f8"))
    truth = np.diff(target[..., 0].astype("f8"))
    residual = huber((delta - truth) / scales[4])
    shortfall = (
        np.maximum(0, (np.abs(truth) + 0.5) / 2 - np.sign(truth) * delta) / scales[4]
    )
    edges = []
    for i, selected in enumerate(mask):
        terms = []
        if selected.any():
            terms.append(
                (0.75 * residual[i, selected] + 0.25 * shortfall[i, selected]).mean()
            )
        if (~selected).any():
            terms.append(residual[i, ~selected].mean())
        edges.append(np.mean(terms))
    return np.stack((local, path, edges), axis=-1)


def prices_and_losses(market, config):
    head_scales = np.asarray(config["level_and_edge_scales"], dtype="f4")
    output = {}
    for period, addresses in config["addresses"].items():
        raw = np.stack([market.get(a, 512) for a in addresses])
        o, h, low, c = np.moveaxis(raw["value"][..., :4].astype("f8"), -1, 0)
        b = 1e4 * np.log(c / o)
        g = np.concatenate(
            (np.zeros_like(b[:, :1]), 1e4 * np.log(o[:, 1:] / c[:, :-1])), axis=1
        )
        u, d = 1e4 * np.log(h / np.maximum(o, c)), 1e4 * np.log(np.minimum(o, c) / low)
        cumulative = np.cumsum(b + g, axis=1)
        physical = np.stack((1e4 * np.log(c / o[:, :1]), b, u, d), axis=-1)
        direct_feature = np.arcsinh(
            1000
            * np.stack(
                (
                    (c - o) / o,
                    (h - np.maximum(o, c)) / o,
                    (np.minimum(o, c) - low) / o,
                    np.concatenate(
                        (np.zeros_like(b[:, :1]), (o[:, 1:] - c[:, :-1]) / c[:, :-1]),
                        axis=1,
                    ),
                ),
                axis=-1,
            )
        ).astype("f4")
        # Finite softplus inverse; zero wicks approached within 1e-12 log bp.
        wick_raw = np.log(
            np.expm1(np.maximum(np.stack((u, d), -1), 1e-12) / head_scales[2:4])
        )
        decoded = {}
        for arm in ("local", "direct"):
            first = (
                g / config["gap_scale_log_bp"]
                if arm == "local"
                else physical[..., 0] / head_scales[0]
            )
            rr = np.concatenate(
                (first[..., None], (b / head_scales[1])[..., None], wick_raw), -1
            ).astype("f4")
            fields = physical_fields(
                torch.from_numpy(rr),
                torch.from_numpy(head_scales),
                arm,
                config["gap_scale_log_bp"],
            )
            q = quotes(fields, torch.from_numpy(o[:, 0])).numpy()
            true = raw["value"][..., :4]
            decoded[arm] = {
                "max_ohlc_relative_bp_error": float(
                    np.max(np.abs(q / true - 1) * 10000)
                ),
                "max_input_feature_error": float(
                    np.max(np.abs(local_features(fields).numpy() - direct_feature))
                ),
            }
            assert decoded[arm]["max_ohlc_relative_bp_error"] < 0.01
        # Independent true-turn union: every leg counted at most once.
        change = 1e4 * np.log(c[:, 1:] / c[:, :-1])
        centers = ((change[:, :-1] > 0.5) & (change[:, 1:] < -0.5)) | (
            (change[:, :-1] < -0.5) & (change[:, 1:] > 0.5)
        )
        mask = np.zeros_like(change, dtype=bool)
        mask[:, :-1] = centers
        mask[:, 1:] |= centers
        np.testing.assert_array_equal(mask, turning_edges(c))
        target = physical.astype("f4")
        pred = target.copy()
        pos = np.arange(512)
        pred[..., 0] += 3 * np.sin(pos / 7) + 0.001 * pos
        pred[..., 1] += 0.2 * np.cos(pos / 5)
        pred[..., 2] = 0.8 * pred[..., 2] + 0.15
        pred[..., 3] = 1.2 * pred[..., 3] + 0.1
        pred[:, 0, 0] = pred[:, 0, 1]
        cell = config["by_period"][period]
        scales = np.asarray(cell["scales_log_bp"], dtype="f4")
        fscale = np.asarray(cell["feature_scales"], dtype="f4")
        expected = loss_reference(pred, target, direct_feature, mask, scales, fscale)
        actual = per_window(
            *map(torch.from_numpy, (pred, target, mask, scales, fscale, direct_feature))
        ).numpy()
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)
        output[period] = {
            "windows": len(addresses),
            "bars": int(o.size),
            "decoded": decoded,
            "float64_cumulative_vs_direct_max_log_bp": float(
                np.max(np.abs(cumulative - physical[..., 0]))
            ),
            "independent_loss_max_absolute_error": np.abs(actual - expected)
            .max(0)
            .tolist(),
            "true_turn_centers": int(centers.sum()),
            "distinct_turn_edges": int(mask.sum()),
            "shared_turn_legs_removed": int(2 * centers.sum() - mask.sum()),
        }
    return output


def sampling_and_budget(market):
    tables = {}
    for period in (1, 5, 15):
        ids, total = [], []
        for i, (_, _, p, split, _, count) in enumerate(market.runs):
            if (p, split) == (period, "train") and count >= 513:
                ids.append(i)
                total.append((total[-1] if total else 0) + count - 512)
        tables[period] = (ids, total)
    counts = dict.fromkeys(tables, 0)
    digest = "0" * 64
    expected_digest = digest
    tiers = {}
    sealed_exposures = json.loads((ROOT / "configs/exposure.json").read_text())
    for step in range(1, 32769):
        rng = np.random.default_rng(np.random.SeedSequence([731, step]))
        plan = [(1, 5, 15)[(step + i) % 3] for i in range(16)]
        expected = []
        for p in (1, 5, 15):
            ids, total = tables[p]
            for rank in rng.integers(total[-1], size=plan.count(p)):
                row = bisect.bisect_right(total, rank)
                expected.append((ids[row], int(rank - (total[row - 1] if row else 0))))
        rng.shuffle(expected)
        actual = market.training(step)
        assert actual == expected
        for idx, off in actual:
            _, _, p, split, _, length = market.runs[idx]
            assert split == "train" and 0 <= off <= length - 513
            counts[p] += 1
        expected_digest = hashlib.sha256(
            bytes.fromhex(expected_digest)
            + b"".join(struct.pack(">II", *a) for a in expected)
        ).hexdigest()
        digest = exposure_digest(digest, actual)
        assert digest == expected_digest
        if step % 256 == 0:
            assert digest == sealed_exposures[str(step)]
        if step in DESIGN["step_tiers"]:
            tiers[step] = {
                "mother_windows": step * 16,
                "state_windows": step * 32,
                "period_mother_counts": counts.copy(),
                "exposure_chain_sha256": digest,
            }
    addresses = market.training(1)
    actual = batch(market, addresses, True, torch.device("cpu"))
    raw = np.stack([market.get(a, 513) for a in addresses])
    assert actual["x"].shape == (32, 512, 6)
    assert np.all(actual["x"].numpy()[:, 0, 3:] == 0)
    for slot, crop in enumerate((raw[:, :-1], raw[:, 1:])):
        expected = 1e4 * np.log(crop["value"][..., 3] / crop["value"][:, :1, 0])
        np.testing.assert_array_equal(
            actual["target"].numpy()[slot * 16 : (slot + 1) * 16, :, 0],
            expected.astype("f4"),
        )
    budgets = []
    for seconds, checkpoint in ((0.5, 2), (1, 3), (1.5, 4), (2, 10)):
        card = {
            "p90_seconds": seconds,
            "checkpoint_write_hash_seconds": checkpoint,
            "micro_pairs": 4,
        }
        chosen = choose_plan(card, 86400, 3600)
        expected = {
            str(s): 4
            * (s * 1.2 * seconds + math.ceil(s / 256) * max(3, 1.5 * checkpoint))
            + 2 * 512 * 1.2 * seconds
            + 10800
            for s in (32768, 24576, 16384, 12288, 8192)
        }
        for key, val in expected.items():
            assert math.isclose(
                val,
                chosen["matrix_seconds_by_tier_including_reserve"][key],
                rel_tol=1e-12,
            )
        target = next((int(s) for s, t in expected.items() if t <= 82800), None)
        assert target == chosen["training_steps"]
        budgets.append(
            {
                "illustrative_seconds_per_update": seconds,
                "checkpoint_write_hash_seconds": checkpoint,
                "remaining_hours": 23,
                "common_steps": target,
                "four_run_estimates_seconds": expected,
            }
        )
    raw = torch.zeros(1, 512, 4, requires_grad=True)
    total_level = physical_fields(raw, torch.ones(5), "local")[..., 0].sum()
    total_level.backward()
    expected = np.arange(512, 0, -1, dtype="f4")
    np.testing.assert_array_equal(raw.grad.numpy()[0, :, 1], expected)
    np.testing.assert_array_equal(raw.grad.numpy()[0, 1:, 0], expected[1:])
    assert raw.grad[0, 0, 0] == 0
    return {
        "all_sealed_step_tiers_checked": tiers,
        "sealed_exposure_checkpoints_compared": 128,
        "paired_crop_anchors_and_first_bar_masks": True,
        "four_run_budget_reference_cases": budgets,
        "cumulative_jacobian_matches_prefix_lengths": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache",
        type=Path,
        default=ROOT.parents[1]
        / "experiments/20261207_single_period_memory_v1/runs/local_qualification",
    )
    ap.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("arithmetic.json")
    )
    args = ap.parse_args()
    config = json.loads((ROOT / "configs/local-scales.json").read_text())
    market = Market(args.cache)
    assert market.receipt == config["catalog_sha256"]
    with torch.no_grad():
        math_report = prices_and_losses(market, config)
    schedule_report = sampling_and_budget(market)
    result = {
        "release_sha256": release(),
        "catalog_sha256": market.receipt,
        "audit_script_sha256": sha(__file__),
        "real_neural_execution": False,
        "method": "independent NumPy equations vs released arithmetic; no network or optimizer",
        "prices_and_losses": math_report,
        "schedule_and_budget": schedule_report,
    }
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output.exists() and args.output.read_text() != text:
        raise ValueError("Refusing to overwrite a different audit result")
    args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
