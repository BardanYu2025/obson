"""Four paired runs of one bounded output-parameterization question."""

import gc
import json
import shutil
import tarfile

import numpy as np
import torch

from .common import DESIGN, EVALUATION, ROOT, atomic, save_json, sha
from .balance import calibrate, parameter_digest
from .budget import TimeBudgetExceeded, check_remaining_pair, lock_plan
from .evaluate import full_ranges, primary_verdict, shared_scope
from .package import export, review_package
from .probe import run_probe
from .runtime import init, preflight, train
from .score import score, metrics


def verify_initializations(work, identity, device, weights):
    """Compare both real formal seeds before spending any formal updates."""
    path = work / "initialization-plan.json"
    if path.is_file():
        old = json.loads(path.read_text())
        if old["identity"] != identity or set(old["by_seed"]) != set(
            map(str, DESIGN["seeds"])
        ):
            raise ValueError("Initialization plan identity changed")
        return old["by_seed"]
    hashes = {}
    for seed in DESIGN["seeds"]:
        pair = []
        for arm in DESIGN["arms"]:
            net, opt = init(seed, device, arm, weights)
            pair.append(parameter_digest(net))
            del net, opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if pair[0] != pair[1]:
            raise ValueError(
                f"Formal seed {seed} has different learned initialization across arms"
            )
        hashes[str(seed)] = pair[0]
    save_json(path, {"identity": identity, "by_seed": hashes, "optimizer_updates": 0})
    return hashes


def matrix_preflight(market, work, identity, device, weights):
    path = work / "preflight.json"
    if path.is_file():
        card = json.loads(path.read_text())
        if (card["identity"], card["gpu"], card["total_bytes"]) != (
            identity,
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_properties(device).total_memory,
        ):
            raise ValueError("The matrix must use its original source and GPU profile")
        return card
    profiles = {}
    for arm in DESIGN["arms"]:
        folder = work / "profiles" / arm
        folder.mkdir(parents=True, exist_ok=True)
        profiles[arm] = preflight(
            market, folder, {**identity, "arm": arm}, device, arm, weights
        )
    feasible = [
        {c["micro_pairs"]: c for c in profiles[a]["candidates"] if "p90_seconds" in c}
        for a in DESIGN["arms"]
    ]
    common = set.intersection(*(set(c) for c in feasible))
    if not common:
        raise RuntimeError(
            "No common microbatch fits both arms including gradient audit"
        )
    micro = min(common, key=lambda m: sum(c[m]["p90_seconds"] for c in feasible))
    final = {}
    for arm in DESIGN["arms"]:
        folder = work / "profiles" / ("common-" + arm)
        folder.mkdir(parents=True, exist_ok=True)
        final[arm] = preflight(
            market, folder, {**identity, "arm": arm}, device, arm, weights, micro
        )
    # Include the measured cost of full-parameter task audits in the time budget.
    rate = max(
        c["p90_seconds"]
        + max(0, c["audited_update_seconds"] - c["p90_seconds"])
        / DESIGN["gradient_audit_every"]
        for c in final.values()
    )
    card = {
        "identity": identity,
        "gpu": torch.cuda.get_device_name(device),
        "total_bytes": torch.cuda.get_device_properties(device).total_memory,
        "micro_pairs": micro,
        "p90_seconds": rate,
        "peak_reserved": max(c["peak_reserved"] for c in final.values()),
        "checkpoint_bytes": max(c["checkpoint_bytes"] for c in final.values()),
        "checkpoint_write_hash_seconds": max(
            c["checkpoint_write_hash_seconds"] for c in final.values()
        ),
        "loss_weights": weights,
        "profiles": final,
        "run_count": len(DESIGN["run_order"]),
        "includes_amortized_full_gradient_audit": True,
    }
    save_json(path, card)
    return card


def mirror(work, arm):
    dest = work / arm
    dest.mkdir(exist_ok=True)
    for name in (
        "plan.json",
        "wall-clock.json",
        "qualification.json",
        "preflight.json",
        "loss-balance.json",
        "initialization-plan.json",
    ):
        source = (work / name).read_bytes()
        target = dest / name
        if target.exists():
            if target.read_bytes() != source:
                raise ValueError("Arm metadata differs from the common matrix: " + name)
        else:
            with atomic(target) as tmp:
                tmp.write_bytes(source)
    return dest


def paired_comparison(work):
    result = {}
    for seed in DESIGN["seeds"]:
        with np.load(work / "local" / f"seed-{seed}/development/prices-1.npz") as z:
            local = {
                k: z[k]
                for k in (
                    "true",
                    "prediction",
                    "addresses",
                    "time",
                    "market_block",
                    "whole_block",
                )
            }
        with np.load(work / "direct" / f"seed-{seed}/development/prices-1.npz") as z:
            for name in ("true", "addresses", "time", "market_block", "whole_block"):
                np.testing.assert_array_equal(local[name], z[name])
            direct = z["prediction"]
        keep = local["whole_block"]
        blocks = local["market_block"][keep]
        unique = np.unique(blocks)
        if len(unique) < DESIGN["min_blocks"]:
            result[str(seed)] = {"status": "insufficient_support"}
            continue
        cubes = [
            np.stack(
                [score(t, p)[3] for t, p in zip(local["true"][keep], prediction[keep])]
            )
            for prediction in (local["prediction"], direct)
        ]
        grouped = [np.stack([c[blocks == b].sum(0) for b in unique]) for c in cubes]

        raw_metrics = [metrics(g.sum(0)) for g in grouped]
        if any(
            raw_metrics[0][k] < DESIGN["min_centers_each_class"]
            for k in ("peak", "valley")
        ):
            result[str(seed)] = {
                "status": "insufficient_turn_support",
                "metrics": dict(zip(("local", "direct"), raw_metrics)),
            }
            continue

        def difference(a, b):
            x, y = metrics(a), metrics(b)

            # A model that calls no turns must produce a failed report, not crash.
            # Keep the mathematical undefined ratios in raw metrics; use zero only
            # for this predeclared selection convention (also used by absolute gates).
            def gain(key):
                return (x[key] or 0.0) - (y[key] or 0.0)

            return np.array(
                [
                    1 - x["price_mae_bp"] / max(y["price_mae_bp"], 1e-12),
                    gain("peak_recall"),
                    gain("valley_recall"),
                    gain("peak_precision"),
                    gain("valley_precision"),
                ]
            )

        observed = difference(*(g.sum(0) for g in grouped))
        rng = np.random.default_rng([DESIGN["split_seed"], seed, 137])
        draws = []
        for _ in range(DESIGN["bootstrap_draws"]):
            take = rng.integers(len(unique), size=len(unique))
            draws.append(difference(*(g[take].sum(0) for g in grouped)))
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        protected = lo[0] >= -0.05 and min(lo[3:]) >= -0.02
        supported = protected and min(observed[1:3]) >= 0.10 and min(lo[1:3]) > 0
        result[str(seed)] = {
            "status": "scored",
            "windows": int(keep.sum()),
            "market_blocks": len(unique),
            "metrics": dict(zip(("local", "direct"), raw_metrics)),
            "undefined_turn_ratio_selection_value": 0.0,
            "columns": [
                "price_relative_gain",
                "peak_recall_gain",
                "valley_recall_gain",
                "peak_precision_gain",
                "valley_precision_gain",
            ],
            "local_minus_direct": observed.tolist(),
            "paired_95pct_low": lo.tolist(),
            "paired_95pct_high": hi.tolist(),
            "supported_turn_improvement_with_price_and_precision_protection": bool(
                supported
            ),
        }
    return {
        "period": 1,
        "lag_centers": [65, 256],
        "seeds": result,
        "both_seeds_support": all(
            c.get(
                "supported_turn_improvement_with_price_and_precision_protection", False
            )
            for c in result.values()
        ),
        "interpretation": "Comparison of output coordinates under the same new objective and stabilization; this is not a repeat of the old 96G recipe.",
    }


def combined_review(work, decision, split="development"):
    dest = work / "download"
    # Keep the top-level decision beside its package so a later deadline stop can
    # recognize already completed scientific stages without reading arm internals.
    published_decision = dest / (
        "confirmation.json" if split == "final" else "development-decision.json"
    )
    if decision != published_decision:
        source = decision.read_bytes()
        if published_decision.exists() and published_decision.read_bytes() != source:
            raise ValueError("Published matrix decision changed")
        if not published_decision.exists():
            with atomic(published_decision) as tmp:
                tmp.write_bytes(source)
    decision = published_decision
    path = dest / (split + "-review.tar.gz")
    files = {"decision.json": decision, "release.json": ROOT / "release.json"}
    for name in (
        "plan.json",
        "preflight.json",
        "wall-clock.json",
        "loss-balance.json",
        "qualification.json",
        "initialization-plan.json",
    ):
        files[name] = work / name
    arms = DESIGN["arms"] if split == "development" else ["local"]
    for arm in arms:
        report = work / arm / "download" / (split + "-review.tar.gz")
        files[arm + "/" + report.name] = report
        files[arm + "/" + report.name + ".json"] = report.with_name(
            report.name + ".json"
        )
        for f in sorted((work / arm / "download").glob("seed-*.tar.gz.json")):
            files[arm + "/" + f.name] = f
    receipt = path.with_name(path.name + ".json")
    hashes = {k: sha(v) for k, v in files.items()}
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["members"] != hashes or old["sha256"] != sha(path):
            raise ValueError("Published matrix review changed")
        return
    with atomic(path) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as archive:
            for name, source in files.items():
                archive.add(source, arcname=name, recursive=False)
    save_json(
        receipt,
        {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha(path),
            "members": hashes,
        },
    )
    print("Matrix review package:", path, flush=True)


def run_matrix(args, market, work, identity, device, approved):
    from .cli import score_seed, confirm

    balance = calibrate(market, work, identity, device)
    ident = {
        **identity,
        "loss_balance_sha256": sha(work / "loss-balance.json"),
        "loss_weights": balance["weights"],
    }
    initializations = verify_initializations(work, ident, device, balance["weights"])
    ident = {**ident, "paired_initializations": initializations}
    card = matrix_preflight(market, work, ident, device, balance["weights"])
    plan = lock_plan(work, card, ident)
    target = plan["training_steps"]
    if target is None:
        raise TimeBudgetExceeded(
            "The minimum common budget for all four runs does not fit the remaining clock"
        )
    ident = {**ident, "training_steps": target, "plan_sha256": sha(work / "plan.json")}
    print(
        f"Locked FOUR runs at {target} updates each, common micro={card['micro_pairs']}; guarded matrix estimate {plan['matrix_seconds_by_tier_including_reserve'][str(target)] / 3600:.2f}h",
        flush=True,
    )
    if args.action == "preflight":
        return
    arms = {a: mirror(work, a) for a in DESIGN["arms"]}
    identities = {a: {**ident, "arm": a} for a in DESIGN["arms"]}
    if args.action == "confirm":
        confirm(market, arms["local"], identities["local"], device, approved)
        combined_review(work, arms["local"] / "download/confirmation.json", "final")
        return
    if args.action == "run":
        check_remaining_pair(work, plan)
        if not any(work.glob("*/seed-*/latest.json")):
            need = (2 * len(DESIGN["run_order"]) + 2) * card["checkpoint_bytes"] + 2 * (
                1 << 30
            )
            if shutil.disk_usage(work).free < need:
                raise OSError(
                    f"Fresh four-run matrix requires {need / 2**30:.1f} GiB free after cache"
                )
        # Both probes use the same four training pairs, and never initialize a formal run.
        for arm in DESIGN["arms"]:
            probe = run_probe(
                market, arms[arm], identities[arm], card["micro_pairs"], device
            )
            if not probe["seen_window_fit"]:
                raise RuntimeError(
                    f"{arm} failed the sealed four-window fit gate; formal training not started"
                )
    for arm, seed in DESIGN["run_order"]:
        if args.action == "run":
            train(
                market,
                arms[arm],
                identities[arm],
                seed,
                card["micro_pairs"],
                device,
                plan,
            )
        score_seed(market, arms[arm], identities[arm], seed, device, "development")
        export(
            arms[arm] / f"seed-{seed}",
            arms[arm] / "download",
            arms[arm] / "preflight.json",
        )
        gc.collect()
        torch.cuda.empty_cache()
    results = {}
    for seed in DESIGN["seeds"]:
        fingerprints = [
            json.loads((arms[a] / f"seed-{seed}/initialization.json").read_text())[
                "learned_parameter_sha256"
            ]
            for a in DESIGN["arms"]
        ]
        if len(set(fingerprints)) != 1:
            raise ValueError(
                "Formal same-seed learned initialization differs across arms"
            )
    for arm in DESIGN["arms"]:
        runs = [
            json.loads((arms[arm] / f"seed-{s}/development/metrics.json").read_text())
            for s in DESIGN["seeds"]
        ]
        scope = shared_scope(runs)
        verdict = {
            "identity": identities[arm],
            "scope": scope,
            "seeds": DESIGN["seeds"],
            "steps": target,
            "primary_one_minute_65_to_256": primary_verdict(runs),
            "all_eligible_distance_bands": full_ranges(scope),
            "confirmable_scope": {
                p: v
                for p, v in scope.items()
                if int(p) in approved["confirmable_periods"]
            },
            "turn_deadband_log_bp": EVALUATION["turn_deadband_log_bp"],
            "final_scored": False,
            "automatic_extension": False,
        }
        dest = arms[arm] / "download/development-decision.json"
        save_json(dest, verdict)
        review_package(arms[arm], "development", dest)
        results[arm] = verdict
    decision = {
        "identity": ident,
        "arms": results,
        "paired_primary": paired_comparison(work),
        "initializations_verified_equal_by_seed": True,
        "candidate": "local",
        "automatic_fallback_to_direct": False,
        "automatic_extension": False,
    }
    path = work / "download/development-decision.json"
    save_json(path, decision)
    combined_review(work, path)
    print("Development complete; local scope:", results["local"]["scope"], flush=True)
    if (
        args.action == "run"
        and args.confirm_if_qualified
        and results["local"]["confirmable_scope"]
    ):
        confirm(market, arms["local"], identities["local"], device, approved)
        combined_review(work, arms["local"] / "download/confirmation.json", "final")
