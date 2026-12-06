"""Cross minute writing and order supervision from two archived MoE parents."""

import argparse
import gc
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .assets import (
    load_checkpoint,
    release_id,
    restore_package,
    save_checkpoint,
    stage_export,
)
from .common import ROOT, digest, exclusive, identity, json_file, read_json
from .data import open_data
from .decision import conclude, factorial, targeted
from .evaluation import evaluate
from .parent import initialize, verify_baseline
from .runtime import CFG, GIB, child_network, panel_fingerprint, save_prices, setup
from .sampling import TrainingCorpus
from .training import device_stats, draw_step, update

TARGETS = read_json(ROOT / "configs/fit_targets.json")


def progress(folder, meta, corpus, stats, tensors, device):
    tensors = variant_tensors(tensors, meta["variant"])
    rid = identity(meta)
    model, opt = child_network(meta, stats, device)
    step, ledger = load_checkpoint(folder, "last", model, opt, rid)
    if not CFG["parent_step"] <= step <= CFG["steps"]:
        raise ValueError("Invalid continuation checkpoint step")
    if (folder / "complete.json").exists():
        complete = read_json(folder / "complete.json")
        if (
            step != CFG["steps"]
            or complete["steps"] != step
            or complete["run"] != rid
            or complete["exposure"] != ledger["exposure"]
            or complete["scores"] != digest(folder / "scores.json")
            or complete["prices"] != digest(folder / "endpoint-evidence.npz")
        ):
            raise ValueError("Final evidence or identity changed")
        return complete
    print(
        f"{folder.name}: restored {step}, target {CFG['steps']}, micro={meta['micro']}",
        flush=True,
    )
    elapsed = ledger["elapsed_seconds"]
    start = time.monotonic()
    for index in range(step + 1, CFG["steps"] + 1):
        if shutil.disk_usage(folder).free < 2 * GIB:
            raise OSError(
                f"Less than 2 GiB free on {folder}; keep the latest checkpoint"
            )
        if elapsed + time.monotonic() - start >= CFG["wall_hours_per_arm"] * 3600:
            raise TimeoutError("Continuation training time limit reached")
        items, signature = draw_step(
            corpus, stats, meta["seed"], index, count=CFG["primary_per_task"]
        )
        report = update(model, opt, items, tensors, index, CFG, meta["micro"], device)
        ledger["exposure"] = identity([ledger["exposure"], signature])
        ledger["elapsed_seconds"] = elapsed + time.monotonic() - start
        if index == CFG["parent_step"] + 1 or index % CFG["progress_every"] == 0:
            ledger["progress"].append(dict(step=index, **report))
            print(
                f"{folder.name} {index}/{CFG['steps']} loss={report['loss']:.4f} grad={report['grad']:.3g}",
                flush=True,
            )
        if index % 512 == 0:
            fit, _ = evaluate(
                model,
                corpus,
                stats,
                CFG,
                device,
                read_json(ROOT / "configs/fit_monitor.json"),
                split=0,
            )
            json_file(folder / f"fit-monitor-{index:05d}.json", fit)
            print(
                f"{folder.name} FIT {index}: four={fit['four_hits']} turns={fit['interior']['hits']} far={fit['slices']['age']['33-64']['hits']}",
                flush=True,
            )
        if index % CFG["save_every"] == 0 or index == CFG["steps"]:
            save_checkpoint(folder, model, opt, index, ledger, rid)
    scores, data = evaluate(model, corpus, stats, CFG, device)
    if panel_fingerprint(data) != CFG["panel_sha256"]:
        raise ValueError("Development address, raw prices or anchor mismatch")
    json_file(folder / "scores.json", scores)
    save_prices(folder / "endpoint-evidence.npz", data)
    complete = dict(
        run=rid,
        steps=CFG["steps"],
        prices=digest(folder / "endpoint-evidence.npz"),
        scores=digest(folder / "scores.json"),
        exposure=ledger["exposure"],
        elapsed_seconds=ledger["elapsed_seconds"],
    )
    json_file(folder / "complete.json", complete)
    return complete


def replay(folder, corpus, stats, device):
    meta = read_json(folder / "run.json")
    if meta["release"]["release_sha256"] != release_id(False)["release_sha256"]:
        raise ValueError("Wrong restored release")
    verify_baseline(folder, meta)
    model, opt = child_network(meta, stats, device)
    step, trace = load_checkpoint(folder, "last", model, opt, identity(meta))
    complete = read_json(folder / "complete.json")
    if (
        step != CFG["steps"]
        or step != complete["steps"]
        or complete["run"] != identity(meta)
        or trace["exposure"] != complete["exposure"]
        or not opt.state
    ):
        raise ValueError("Restored training checkpoint or exposure mismatch")
    scores, data = evaluate(model, corpus, stats, CFG, device)
    if (
        scores != read_json(folder / "scores.json")
        or panel_fingerprint(data) != CFG["panel_sha256"]
    ):
        raise ValueError("Restored scores or market panel mismatch")
    with np.load(folder / "endpoint-evidence.npz", allow_pickle=False) as archived:
        for k, v in data.items():
            np.testing.assert_array_equal(v, archived[k])
    print("Restored terminal state and entire price panel match", flush=True)


def export_final(folder, download, cache, raw):
    receipt = stage_export(folder, download, "complete.json")
    proof_path = folder / "replay-receipt.json"
    if (
        proof_path.exists()
        and read_json(proof_path)["sha256"] == receipt["verified_sha256"]
    ):
        return read_json(proof_path)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        restored = restore_package(receipt["file"], Path(tmp) / "restored")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.train",
                "replay",
                "--run",
                str(restored / "run"),
                "--cache",
                str(cache),
                "--data-root",
                str(raw),
            ],
            cwd=restored / "experiment",
            check=True,
        )
    proof = dict(
        package=Path(receipt["file"]).name,
        sha256=receipt["verified_sha256"],
        restored_prices_exact=True,
    )
    json_file(proof_path, proof)
    return proof


def archived_completion(folder, download, meta):
    # An interrupted matrix may already have replaced the duplicate working weights
    # with a verified, independently replayed, full checkpoint archive.
    marker = folder / "archived.json"
    if not marker.is_file():
        return None
    row = read_json(marker)
    complete = read_json(folder / "complete.json")
    proof = read_json(folder / "replay-receipt.json")
    name = proof["package"]
    if Path(name).name != name:
        raise ValueError("Invalid archive name")
    path = download / name
    if (
        row["run"] != identity(meta)
        or row["complete"] != digest(folder / "complete.json")
        or complete["run"] != identity(meta)
        or complete["steps"] != CFG["steps"]
        or not proof["restored_prices_exact"]
        or row["archive"] != proof["sha256"]
        or not path.is_file()
        or digest(path) != row["archive"]
        or read_json(Path(str(path) + ".json"))["sha256"] != row["archive"]
        or complete["prices"] != digest(folder / "endpoint-evidence.npz")
        or complete["scores"] != digest(folder / "scores.json")
    ):
        raise ValueError("Archived completion, prices or full package changed")
    return complete, proof


def release_duplicate(folder, download, meta, proof):
    # Only this child's named checkpoint may be evicted. Its recoverable copy is in
    # the verified stage export; the parent and every download package are retained.
    if (
        not proof["restored_prices_exact"]
        or not (download / proof["package"]).is_file()
    ):
        raise ValueError("Terminal replay is required before reclaiming scratch space")
    index = read_json(folder / "checkpoints.json")
    if set(index) != {"last"} or index["last"]["step"] != CFG["steps"]:
        raise ValueError("Unexpected terminal checkpoint inventory")
    weight = (folder / index["last"]["path"]).resolve()
    if weight.parent != (folder / "weights").resolve() or weight.suffix != ".pt":
        raise ValueError("Unexpected terminal working path")
    json_file(
        folder / "archived.json",
        dict(
            run=identity(meta),
            archive=proof["sha256"],
            complete=digest(folder / "complete.json"),
        ),
    )
    weight.unlink(missing_ok=True)


def variant_tensors(tensors, variant):
    return dict(
        tensors,
        order_weight=CFG["order_weight"] if variant in ("order", "combined") else 0.0,
        age_weights=CFG["age_weights"],
    )


def benchmark(folder, meta, corpus, stats, tensors, device):
    # Two throwaway updates. Formal training reloads its own saved weights, optimizer and RNG.
    receipt = folder / "preflight-cost.json"
    if receipt.is_file():
        prior = read_json(receipt)
        if prior["run"] != identity(meta):
            raise ValueError("Wrong preflight identity")
        return prior
    model, opt = child_network(meta, stats, device)
    step, _ = load_checkpoint(folder, "last", model, opt, identity(meta))
    if step != CFG["parent_step"]:
        raise ValueError("Missing preflight record for started run")
    settings = variant_tensors(tensors, meta["variant"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for index in (step + 1, step + 2):
        torch.cuda.synchronize()
        start = time.monotonic()
        items, _ = draw_step(
            corpus, stats, meta["seed"], index, count=CFG["primary_per_task"]
        )
        update(model, opt, items, settings, index, CFG, meta["micro"], device)
        torch.cuda.synchronize()
        duration = time.monotonic() - start
    cost = dict(
        run=identity(meta),
        second_seconds=duration,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / GIB,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    json_file(receipt, cost)
    print(
        f"{folder.name} preflight: {duration:.2f} s/update, {cost['peak_reserved_gib']:.2f} GiB reserved",
        flush=True,
    )
    return cost


def summarize(out, download, sources, completed, packages, release):
    prices, results, contrasts, scores = {}, {}, {}, {}
    for seed in CFG["seeds"]:
        seed_key = str(seed)
        control = out / "runs" / f"control-{seed}"
        baseline_scores = read_json(control / "parent-scores.json")
        control_scores = read_json(control / "scores.json")
        arm_results, arm_scores = {}, {}
        with (
            np.load(control / "parent-prices.npz", allow_pickle=False) as baseline,
            np.load(control / "endpoint-evidence.npz", allow_pickle=False) as reference,
        ):
            for name in CFG["panel_keys"]:
                if name in prices:
                    np.testing.assert_array_equal(prices[name], baseline[name])
                else:
                    prices[name] = baseline[name]
            prices["parent_" + seed_key] = baseline["price"]
            for variant in CFG["variants"]:
                key = f"{variant}-{seed}"
                folder = out / "runs" / key
                if (
                    sources[key]["parent"] != sources[f"control-{seed}"]["parent"]
                    or sources[key]["parent_prices"]
                    != sources[f"control-{seed}"]["parent_prices"]
                    or completed[key]["exposure"]
                    != completed[f"control-{seed}"]["exposure"]
                ):
                    raise ValueError(f"Different parent or training addresses at {key}")
                after = read_json(folder / "scores.json")
                arm_scores[variant] = after
                with np.load(
                    folder / "endpoint-evidence.npz", allow_pickle=False
                ) as final:
                    row = {
                        "parent": targeted(
                            seed, baseline_scores, after, baseline, final, CFG
                        )
                    }
                    if variant != "control":
                        row["control"] = targeted(
                            seed,
                            control_scores,
                            after,
                            reference,
                            final,
                            CFG,
                            same_budget=True,
                        )
                    prices[key] = final["price"]
                    arm_results[variant] = row
        scores[seed_key] = dict(parent=baseline_scores, arms=arm_scores)
        results[seed_key] = arm_results
        contrasts[seed_key] = factorial(arm_scores)
    decision = conclude(results, CFG)
    path = download / "minute-memory-prices.npz"
    save_prices(path, prices)
    json_file(
        download / "minute-memory-decision.json",
        dict(
            **decision,
            per_seed=results,
            contrasts=contrasts,
            scores=scores,
            sources=sources,
            completed=completed,
            packages=packages,
            release=release,
            panel_sha256=CFG["panel_sha256"],
            prices_sha256=digest(path),
            independent_confirmation=False,
            automatic_extension=False,
        ),
    )
    print("Development verdict:", decision, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["matrix", "preflight", "replay"], nargs="?", default="matrix"
    )
    for name, env, default in [
        ("cache", "BABEL_CACHE", "/root/autodl-tmp/babel_state_v6"),
        ("data-root", "BABEL_DATA_ROOT", "/root/autodl-tmp/tqdata_2015"),
        ("parents", "BABEL_MINUTE_PARENTS", "/root/babel-moe-continuation/download"),
        ("output", "BABEL_MINUTE_OUTPUT", "/root/babel-moe-minute-memory"),
    ]:
        parser.add_argument(
            "--" + name, type=Path, default=os.environ.get(env, default)
        )
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    device = setup()
    release = release_id(args.action != "replay")
    cache, raw = args.cache.resolve(), args.data_root.resolve()
    if not (cache / "catalogue.json").exists():
        raise FileNotFoundError(
            f"Set BABEL_CACHE to the verified original cache: {cache}"
        )
    out, parents = args.output.resolve(), args.parents.resolve()
    download = out / "download"
    if args.action != "replay":
        for protected in (parents, cache, raw):
            if out.is_relative_to(protected) or protected.is_relative_to(out):
                raise ValueError(
                    "Continuation output must be separate from source packages and data"
                )
        for seed in CFG["seeds"]:
            if all(
                (out / "runs" / f"{variant}-{seed}/run.json").is_file()
                for variant in CFG["variants"]
            ):
                continue
            archive = parents / CFG["parents"][str(seed)]["name"]
            if not archive.is_file():
                raise FileNotFoundError(
                    f"Missing verified step-{CFG['parent_step']} parent: {archive}. Set BABEL_MINUTE_PARENTS."
                )
    print("Checking cached data and source identities", flush=True)
    corpus, stats = open_data(cache, raw)
    if args.action == "replay":
        if args.run is None:
            parser.error("replay requires --run")
        replay(args.run, corpus, stats, device)
        return

    def stopping(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stopping)
    with exclusive(out / ".matrix.lock"):
        download.mkdir(exist_ok=True)
        free = shutil.disk_usage(out).free / GIB
        print(
            f"Output {out}: {free:.1f} GiB free. For a fresh matrix allow about 10 GiB separately from parents and data.",
            flush=True,
        )
        if free < 2 and not all(
            (out / "runs" / f"{v}-{s}" / "archived.json").is_file()
            for v in CFG["variants"]
            for s in CFG["seeds"]
        ):
            raise OSError(
                "Less than 2 GiB free on the output filesystem. Choose BABEL_MINUTE_OUTPUT on a volume with space."
            )
        print("Checking eligible mixed-task addresses", flush=True)
        corpus = TrainingCorpus(corpus, TARGETS["ticks"])
        if corpus.summary() != read_json(ROOT / "configs/training_pools.json"):
            raise ValueError("Training endpoint inventory changed")
        tensors = device_stats(stats, TARGETS, device)
        sources, timings = {}, {}
        for variant in CFG["variants"]:
            for seed in CFG["seeds"]:
                key = f"{variant}-{seed}"
                folder = out / "runs" / key
                sources[key] = initialize(
                    folder, seed, parents, release, corpus, stats, device, variant
                )
                if seed == CFG["seeds"][0]:
                    timings[variant] = benchmark(
                        folder, sources[key], corpus, stats, tensors, device
                    )
        estimate = (
            sum(t["second_seconds"] for t in timings.values())
            * len(CFG["seeds"])
            * (CFG["steps"] - CFG["parent_step"])
            / 3600
        )
        json_file(
            download / "preflight.json",
            dict(
                release=release,
                sources=sources,
                measurements=timings,
                update_only_hours=estimate,
            ),
        )
        print(
            f"Eight runs: estimated {estimate:.1f} hours of updates, plus evaluation, checkpoints and packages",
            flush=True,
        )
        if args.action == "preflight":
            return
        completed, packages = {}, {}
        for key, meta in sources.items():
            folder = out / "runs" / key
            try:
                prior = archived_completion(folder, download, meta)
                if prior is not None:
                    completed[key], packages[key] = prior
                    release_duplicate(folder, download, meta, packages[key])
                    continue
                completed[key] = progress(folder, meta, corpus, stats, tensors, device)
                gc.collect()
                torch.cuda.empty_cache()
                packages[key] = export_final(folder, download, cache, raw)
                release_duplicate(folder, download, meta, packages[key])
            except (Exception, KeyboardInterrupt) as exc:
                marker = f"interruption-{time.time_ns()}.json"
                note = dict(
                    run=key, release=release, error=f"{type(exc).__name__}: {exc}"
                )
                json_file(download / marker, note)
                if (
                    not (folder / "complete.json").exists()
                    and shutil.disk_usage(download).free >= 2 * GIB
                ):
                    json_file(folder / marker, note)
                    stage_export(folder, download, marker, "interruption-receipt.json")
                raise
        summarize(out, download, sources, completed, packages, release)


if __name__ == "__main__":
    main()
