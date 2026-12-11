"""Audit the frozen losses on exported OHLC; no network or checkpoint is executed."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from verify import EXPERIMENT, arrays, load_package

sys.path.insert(0, str(EXPERIMENT))
from src.common import DESIGN, EVALUATION  # noqa: E402
from src.loss import per_window  # noqa: E402
from src.prices import physical_fields, targets, turning_edges  # noqa: E402
from price_trace import analytic_descent, turn_counts  # noqa: E402


NAMES = ("level", "shape", "ordinary_edges", "turn_regression", "turn_margin")


def components(pred, target, mask, scales):
    """Split the original three groups into five already-weighted contributions."""
    parts = per_window(pred, target, mask, scales)
    delta, truth = torch.diff(pred[..., 0]), torch.diff(target[..., 0])
    error = F.smooth_l1_loss(delta / scales[4], truth / scales[4], reduction="none")
    margin = (truth.abs() + EVALUATION["turn_deadband_log_bp"]) / 2
    shortfall = F.relu(margin - truth.sign() * delta) / scales[4]
    nt, no = mask.sum(1), (~mask).sum(1)
    share = DESIGN["turn_edge_share"]
    wt = torch.where(no == 0, 1.0, share) / nt.clamp_min(1).to(pred.dtype)
    wo = torch.where(nt == 0, 1.0, 1 - share) / no.clamp_min(1).to(pred.dtype)
    w0, w1, w2 = DESIGN["loss_weights"]
    m = DESIGN["turn_margin_share"]
    out = torch.stack(
        (
            w0 * parts[:, 0],
            w1 * parts[:, 1],
            w2 * wo * (error * ~mask).sum(1),
            w2 * wt * (1 - m) * (error * mask).sum(1),
            w2 * wt * m * (shortfall * mask).sum(1),
        ),
        dim=1,
    )
    original = parts @ parts.new_tensor(DESIGN["loss_weights"])
    torch.testing.assert_close(out.sum(1), original, atol=1e-14, rtol=1e-12)
    return parts, out


def raw_pullback(gradient, fields, scales):
    """Jacobian of the actual final price conversion, including p[0] = b[0]."""
    result = gradient * scales[:4]
    result[:, 0, 1] += gradient[:, 0, 0] * scales[1]
    result[:, 0, 0] = 0
    result[..., 2:] *= -np.expm1(-fields[..., 2:] / scales[2:4])
    return result


def gram(grads):
    vectors = np.stack([g.ravel() for g in grads])
    dots = vectors @ vectors.T
    norms = np.sqrt(np.diag(dots))
    return {"norms": norms.tolist(), "cosines": (dots / np.outer(norms, norms)).tolist()}


def check_conversion():
    # Synthetic output arithmetic checks the shared first-body coordinate and softplus.
    generator = torch.Generator().manual_seed(1701)
    raw = torch.randn(3, 512, 4, generator=generator, requires_grad=True)
    scales = torch.tensor([312.0, 15.7, 8.6, 9.0, 15.9])
    fields = physical_fields(raw, scales)
    g = torch.randn(fields.shape, generator=generator)
    actual = torch.autograd.grad((g * fields).sum(), raw)[0].numpy()
    manual = raw_pullback(g.numpy(), fields.detach().numpy(), scales.numpy())
    np.testing.assert_allclose(actual, manual, atol=1e-5, rtol=2e-6)
    return float(np.abs(actual - manual).max())


def audit_output(z, scales):
    keep = z["whole_block"]
    real, price = z["true"][keep], z["state"][keep]
    observed = torch.tensor(targets(real), dtype=torch.float64)
    fields = torch.tensor(targets(price), dtype=torch.float64, requires_grad=True)
    mask = torch.tensor(turning_edges(real[..., 3]))
    parts, contributions = components(fields, observed, mask, torch.tensor(scales))
    grads = [
        torch.autograd.grad(t, fields, retain_graph=True)[0].numpy()
        for t in contributions.mean(0)
    ]
    groups = [grads[0], grads[1], sum(grads[2:])]
    raw = [raw_pullback(g, fields.detach().numpy(), scales) for g in groups]
    double = -sum(groups)[..., 0] * len(real)
    double[:, 0] = 0
    analytic = analytic_descent(real, price, scales)
    np.testing.assert_allclose(double, analytic, atol=1e-14, rtol=1e-12)
    turns = {
        label: turn_counts(real, price, -g[..., 0])
        for label, g in (
            ("turn_margin_only", grads[4]),
            ("turn_regression_and_margin", grads[3] + grads[4]),
            ("all_adjacent_edges", groups[2]),
            ("all_three_groups", sum(groups)),
        )
    }
    flat = np.broadcast_to(real[:, :1, :1], real.shape).copy()
    flat_parts = per_window(
        torch.tensor(targets(flat)), observed, mask, torch.tensor(scales)
    )
    return {
        "paired_windows": len(real),
        "market_blocks": len(np.unique(z["market_block"][keep])),
        "unweighted_group_losses": parts.mean(0).detach().tolist(),
        "weighted_component_losses": contributions.mean(0).detach().tolist(),
        "flat_group_losses": flat_parts.mean(0).tolist(),
        "total_loss": float(contributions.sum(1).mean().detach()),
        "flat_total_loss": float(flat_parts.mean(0) @ flat_parts.new_tensor(DESIGN["loss_weights"])),
        "output_field_components": gram(grads),
        "output_field_groups": gram(groups),
        "pre_price_conversion_groups": gram(raw),
        "windows_with_negative_level_vs_adjacent_dot": int(
            ((groups[0] * groups[2]).sum((1, 2)) < 0).sum()
        ),
        "turn_directions_native_lag_65_to_256": turns,
        "maximum_analytic_derivative_difference": float(np.abs(double - analytic).max()),
    }


def audit_logged_gradients(outer, seed, training):
    records = sorted(
        (int(Path(k).stem), json.loads(v))
        for k, v in outer.items()
        if k.startswith(f"seed-{seed}/gradients/")
    )
    assert [s for s, _ in records] == list(range(256, 32769, 256))
    assert all(
        set(r) == {"level_to_state_norm", "shape_to_state_norm", "signed_edges_to_state_norm", "module_norms", "distinct_pairs_in_update"}
        for _, r in records
    )
    norms = np.array(
        [[r[k + "_to_state_norm"] for k in ("level", "shape", "signed_edges")] for _, r in records]
    )
    assert np.isfinite(norms).all() and (norms > 0).all()
    assert records[-1][1] == training["last_audit"]
    return {
        "samples": len(records),
        "state_norm_terms_unweighted": True,
        "edge_over_level_norm_min_median_max": np.quantile(norms[:, 2] / norms[:, 0], [0, .5, 1]).tolist(),
        "edge_over_shape_norm_min_median_max": np.quantile(norms[:, 2] / norms[:, 1], [0, .5, 1]).tolist(),
        "edge_is_largest_state_gradient_samples": int((norms.argmax(1) == 2).sum()),
        "last": records[-1][1],
        "parameter_pairwise_gradient_directions_recorded": False,
        "actual_optimizer_update_directions_recorded": False,
        "logged_training": {k: training[k] for k in ("intervals", "last_global_norm", "largest_logged_norm", "largest_at_step")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = Path(__file__).resolve().parent
    inner, outer, info = load_package(args.archive)
    plan = json.loads(inner["plan.json"])
    # In this run the audited first microbatch was the entire 16-pair/32-window update.
    assert plan["micro_pairs"] == DESIGN["pairs_per_update"] == 16
    scales = np.array(json.loads((EXPERIMENT / "configs/scales.json").read_text())["scales_log_bp"])
    historical = json.loads((report / "audit.json").read_text())
    result = {
        "archive_sha256": info["outer_sha256"],
        "release_identity": info["release_identity"],
        "kind": "posthoc_output_arithmetic_and_existing_training_logs",
        "network_or_checkpoint_execution": False,
        "component_names": NAMES,
        "group_names": ["level", "shape", "adjacent_edges"],
        "nominal_component_weights_when_both_edge_sets_exist": [1/3, 1/3, 1/6, 1/8, 1/24],
        "scales_log_bp": scales.tolist(),
        "conversion_derivative_check_max_abs": check_conversion(),
        "micro_pairs": plan["micro_pairs"],
        "windows_per_audited_update": 32,
        "output_gradient_scope": "Independent decoded coordinates, no shared parameter Jacobian; direction does not assert a realized update or a hit.",
        "seeds": {},
    }
    for seed in DESIGN["seeds"]:
        result["seeds"][str(seed)] = {
            "periods": {str(p): audit_output(arrays(inner, seed, p), scales) for p in (1, 5, 15)},
            "logged_gradients": audit_logged_gradients(outer, seed, historical["training"][str(seed)]),
        }
    with args.output.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
