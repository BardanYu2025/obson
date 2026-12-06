"""Continue only the two archived MoE parents and compare each to its own prices."""

import argparse
import gc
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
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
from .decision import paired, verdict
from .evaluation import evaluate
from .parent import initialize, verify_baseline
from .runtime import CFG, GIB, network, panel_fingerprint, save_prices, setup
from .sampling import TrainingCorpus
from .training import device_stats, draw_step, update

TARGETS = read_json(ROOT / "configs/fit_targets.json")


def progress(folder, meta, corpus, stats, tensors, device):
    rid = identity(meta)
    model, opt = network("moe", meta["seed"], stats, device)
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
                f"{folder.name} FIT {index}: four={fit['four_hits']} turns={fit['interior']['hits']}",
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
    model, opt = network("moe", meta["seed"], stats, device)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["matrix", "preflight", "replay"], nargs="?", default="matrix"
    )
    for name, env, default in [
        ("cache", "BABEL_CACHE", "/root/autodl-tmp/babel_state_v6"),
        ("data-root", "BABEL_DATA_ROOT", "/root/autodl-tmp/tqdata_2015"),
        ("parents", "BABEL_MOE_PACKAGES", "/root/babel-embedding-v2/download"),
        ("output", "BABEL_MOE_CONT_OUTPUT", "/root/babel-moe-continuation"),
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
            run_folder = out / "runs" / f"moe-{seed}"
            archive = parents / CFG["parents"][str(seed)]["name"]
            if not run_folder.exists() and not archive.is_file():
                raise FileNotFoundError(
                    f"Missing step-8192 archive: {archive}. Set BABEL_MOE_PACKAGES to its directory."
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
        print("Checking eligible mixed-task addresses", flush=True)
        corpus = TrainingCorpus(corpus, TARGETS["ticks"])
        if corpus.summary() != read_json(ROOT / "configs/training_pools.json"):
            raise ValueError("Training endpoint inventory changed")
        tensors = device_stats(stats, TARGETS, device)
        sources = {}
        for seed in CFG["seeds"]:
            folder = out / "runs" / f"moe-{seed}"
            sources[seed] = initialize(
                folder, seed, parents, release, corpus, stats, device
            )
        json_file(download / "preflight.json", {"release": release, "sources": sources})
        if args.action == "preflight":
            return
        pairs, completed, packages, scores, prices = {}, {}, {}, {}, {}
        for seed, meta in sources.items():
            key = str(seed)
            folder = out / "runs" / f"moe-{seed}"
            try:
                completed[key] = progress(folder, meta, corpus, stats, tensors, device)
                gc.collect()
                torch.cuda.empty_cache()
                packages[key] = export_final(folder, download, cache, raw)
            except (Exception, KeyboardInterrupt) as exc:
                marker = f"interruption-{time.time_ns()}.json"
                note = dict(
                    seed=seed, release=release, error=f"{type(exc).__name__}: {exc}"
                )
                json_file(download / marker, note)
                if (
                    not (folder / "complete.json").exists()
                    and shutil.disk_usage(download).free >= 2 * GIB
                ):
                    json_file(folder / marker, note)
                    stage_export(folder, download, marker, "interruption-receipt.json")
                raise
            before = read_json(folder / "parent-scores.json")
            after = read_json(folder / "scores.json")
            scores[key] = dict(before=before, after=after)
            with ExitStack() as stack:
                base, final = [
                    stack.enter_context(np.load(folder / name, allow_pickle=False))
                    for name in ("parent-prices.npz", "endpoint-evidence.npz")
                ]
                pairs[key] = paired(seed, before, after, base, final, CFG)
                for name in CFG["panel_keys"]:
                    if name not in prices:
                        prices[name] = base[name]
                    else:
                        np.testing.assert_array_equal(prices[name], base[name])
                prices["before_" + key], prices["after_" + key] = (
                    base["price"],
                    final["price"],
                )
            print(f"moe-{seed} paired comparison: {pairs[key]}", flush=True)
        price_path = download / "continuation-prices.npz"
        save_prices(price_path, prices)
        decision = verdict(pairs, CFG["seeds"])
        json_file(
            download / "continuation-decision.json",
            dict(
                decision=decision,
                per_seed=pairs,
                scores=scores,
                sources=sources,
                completed=completed,
                packages=packages,
                release=release,
                panel_sha256=CFG["panel_sha256"],
                prices_sha256=digest(price_path),
                independent_confirmation=False,
                automatic_extension=False,
            ),
        )
        print("Development verdict:", decision, flush=True)


if __name__ == "__main__":
    main()
