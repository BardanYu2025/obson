"""Fresh, paired runs. Resume accepts only a checkpoint of this exact run identity."""

import argparse
import hashlib
import os
import random
import shutil
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .assets import (
    environment,
    load_checkpoint,
    release_id,
    save_checkpoint,
    stage_export,
)
from .common import ROOT, digest, exclusive, identity, json_file, read_json
from .dataset import Corpus, build, snapshot, verify_cache
from .monitor import STUDY, assess, monitor, select
from .objective import optimizer, update
from .model import StateModel
from .views import sample


def setup_device():
    if not torch.cuda.is_available() or torch.version.cuda != "12.8":
        raise RuntimeError("Real model execution requires AutoDL CUDA 12.8")
    for line in (ROOT / "requirements.lock").read_text().splitlines():
        package, pinned = line.split("==")
        if package != "pytest" and version(package).split("+")[0] != pinned:
            raise ValueError(f"Install {package}=={pinned}")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


def ready(data_root, cache):
    rec = read_json(ROOT / "configs/fit_scales.json")
    if not (cache / "catalogue.json").is_file():
        build(data_root, cache)
    if (
        digest(cache / "catalogue.json") != rec["catalogue"]
        or rec["snapshot"] != identity(snapshot())
        or rec["scope"] is not None
    ):
        raise ValueError("Cache catalogue does not match the locked raw data")
    verify_cache(cache, rec["snapshot"])
    return Corpus(cache), {
        k: np.array(v, dtype=float) for k, v in rec["scales"].items()
    }


def initialize(arm, seed, stats, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = StateModel(arm, stats, **STUDY["encoder"]).to(device)
    # Buffers are fixed data statistics. Fingerprint trainable parameters separately.
    fingerprint = hashlib.sha256()
    for name, param in model.named_parameters():
        fingerprint.update(name.encode())
        fingerprint.update(param.detach().cpu().contiguous().numpy().tobytes())
    return model, optimizer(model), fingerprint.hexdigest()


def scales_for(recipe, device):
    if recipe == "original":
        return None
    if recipe != "path64":
        raise ValueError(recipe)
    return torch.tensor(
        read_json(ROOT / "configs/path_scales.json")["sd"],
        dtype=torch.float64,
        device=device,
    )


def preflight(corpus, stats, work, release, device):
    receipt = work / "preflight.json"
    key = {
        "release": release,
        "device": torch.cuda.get_device_name(device),
        "microbatch": STUDY["microbatch"],
        "catalogue": read_json(ROOT / "configs/fit_scales.json")["catalogue"],
    }
    if receipt.exists() and read_json(receipt)["identity"] == key:
        return
    samples = []
    for arm in STUDY["arms"]:
        for recipe in STUDY["recipes"]:
            model, opt, initial = initialize(arm, 47, stats, device)
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            info = update(
                model,
                opt,
                corpus,
                stats,
                47,
                1,
                STUDY["cap"],
                microbatch=STUDY["microbatch"],
                path_scales=scales_for(recipe, device),
            )
            torch.cuda.synchronize()
            if recipe == "path64" and not (
                info["path_slots"] and info["path_auxiliary"] > 0
            ):
                raise ValueError(
                    "Dense supervision received no signal during device check"
                )
            case = sample(
                corpus.shard(info["exposure"][0][1]), info["exposure"][0][2], stats
            )

            def probe(net):
                with torch.no_grad():
                    state = net.encode(case)
                    pred = net.read(
                        state,
                        case.query,
                        case.period,
                        case.current,
                        case.block,
                        case.slot,
                        np.flatnonzero(case.period == 0)[-8:],
                    )[0]
                    return state.cpu(), pred.cpu()

            baseline = probe(model)
            if not all(torch.isfinite(t).all() for t in baseline):
                raise ValueError("Nonfinite device preflight")
            with TemporaryDirectory(dir=work) as tmp:
                ident = identity([key, arm, recipe, "disposable"])
                save_checkpoint(tmp, model, opt, 1, [], ident)
                restored, opt2, _ = initialize(arm, 47, stats, device)
                load_checkpoint(tmp, "last", restored, opt2, ident)
                if not all(
                    torch.equal(x, y) for x, y in zip(baseline, probe(restored))
                ):
                    raise ValueError(
                        "Preflight checkpoint restore changed state or prices"
                    )
            samples.append(
                {
                    "arm": arm,
                    "recipe": recipe,
                    "initial": initial,
                    "questions": identity(
                        [info["exposure"], info["description_horizon_minutes"]]
                    ),
                    "seconds": time.monotonic() - started,
                    "peak_bytes": torch.cuda.max_memory_allocated(),
                    "path_slots": info["path_slots"],
                }
            )
            del model, opt, restored, opt2
    if len({r["questions"] for r in samples}) != 1 or any(
        len({r["initial"] for r in samples if r["arm"] == arm}) != 1
        for arm in STUDY["arms"]
    ):
        raise ValueError("Unpaired preflight")
    json_file(receipt, {"identity": key, "trials": samples})


def run_folder(work, recipe, arm, seed):
    return work / "runs" / f"{recipe}-{arm}-{seed}"


def run_identity(release, recipe, arm, seed):
    return {
        "experiment": ROOT.name,
        "release": release,
        "study": identity(STUDY),
        "arm": arm,
        "recipe": recipe,
        "seed": seed,
        "source_weights": [],
        "initial_step": 0,
    }


def train_to(corpus, stats, work, download, release, device, recipe, arm, seed, target):
    folder = run_folder(work, recipe, arm, seed)
    folder.mkdir(parents=True, exist_ok=True)
    identity_fields = run_identity(release, recipe, arm, seed)
    rid = identity(identity_fields)
    meta = folder / "run.json"
    if meta.exists() and read_json(meta)["identity"] != identity_fields:
        raise ValueError(f"Foreign run folder: {folder}")
    if not meta.exists() and any(folder.iterdir()):
        raise ValueError(f"Unidentified run folder: {folder}")
    completion = folder / f"stage-{target}.json"
    if completion.exists():
        result = read_json(completion)
        if (
            result["run"] != rid
            or result["step"] != target
            or result["metrics"] != digest(folder / f"monitor-{target}/metrics.json")
        ):
            raise ValueError("Invalid completed stage")
        # When a later stage superseded the live checkpoint, the earlier independent package must still exist.
        current = read_json(folder / "checkpoints.json")["last"]
        if current["step"] < target:
            raise ValueError("Completed stage is ahead of its checkpoint")
        if current["step"] == target:
            if (
                current != result["checkpoint"]
                or digest(folder / current["path"]) != current["sha256"]
            ):
                raise ValueError("Completed checkpoint changed")
            stage_export(folder, download, completion.name, f"export-{target}.json")
        return result
    model, opt, initial = initialize(arm, seed, stats, device)
    if not meta.exists():
        json_file(
            meta,
            {
                "identity": identity_fields,
                "run": rid,
                "initial_parameter_sha256": initial,
                "environment": environment(),
            },
        )
    elif read_json(meta)["initial_parameter_sha256"] != initial:
        raise ValueError("Random initialization fingerprint changed")
    step, trace = 0, []
    if (folder / "checkpoints.json").exists():
        step, trace = load_checkpoint(folder, "last", model, opt, rid)
    if step > target or len(trace) != step:
        raise ValueError("Checkpoint progress mismatch")
    if not step:
        monitor(model, corpus, stats, folder / "monitor-0")
    scales = scales_for(recipe, device)
    clock = folder / "clock.json"
    elapsed = read_json(clock)["seconds"] if clock.exists() else 0
    start = time.monotonic()
    chain = trace[-1]["questions_chain"] if trace else ""
    try:
        while step < target:
            if elapsed + time.monotonic() - start > STUDY["gpu_hours_per_run"] * 3600:
                raise TimeoutError("Run time budget reached")
            if step % STUDY["checkpoint_every"] == 0 and (
                shutil.disk_usage(folder).free < 2 * 2**30
                or sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
                > STUDY["run_disk_gib"] * 2**30
            ):
                raise OSError("Insufficient disk budget")
            model.train()
            info = update(
                model,
                opt,
                corpus,
                stats,
                seed,
                step + 1,
                STUDY["cap"],
                microbatch=STUDY["microbatch"],
                path_scales=scales,
            )
            step += 1
            chain = identity(
                [chain, info["exposure"], info["description_horizon_minutes"]]
            )
            trace.append(
                {
                    k: info[k]
                    for k in (
                        "step",
                        "lr",
                        "loss",
                        "path_auxiliary",
                        "path_slots",
                        "grad_norms_E_D_A",
                        "description_counts",
                    )
                }
            )
            trace[-1]["questions_chain"] = chain
            if step % STUDY["monitor_every"] == 0:
                score = monitor(model, corpus, stats, folder / f"monitor-{step}")
                print(f"{recipe} {arm}/{seed} {step}: {score['deployed']}", flush=True)
            if step % STUDY["checkpoint_every"] == 0 or step == target:
                save_checkpoint(folder, model, opt, step, trace, rid)
                json_file(clock, {"seconds": elapsed + time.monotonic() - start})
                print(
                    f"{recipe} {arm}/{seed} {step}/{target} losses={info['loss']}",
                    flush=True,
                )
        if elapsed + time.monotonic() - start > STUDY["gpu_hours_per_run"] * 3600:
            raise TimeoutError("Final update exceeded the run time budget")
        result = {
            "run": rid,
            "step": target,
            "questions_chain": chain,
            "initial": initial,
            "metrics": digest(folder / f"monitor-{target}/metrics.json"),
            "checkpoint": read_json(folder / "checkpoints.json")["last"],
        }
        json_file(completion, result)
        stage_export(folder, download, completion.name, f"export-{target}.json")
        return result
    finally:
        json_file(clock, {"seconds": elapsed + time.monotonic() - start})


def matrix(corpus, stats, work, download, release, device):
    pairs = [
        (arm, seed)
        for seed in STUDY["seeds"]
        for arm in (STUDY["arms"] if seed == 42 else reversed(STUDY["arms"]))
    ]
    first = STUDY["stage"]
    evidence = {}
    for arm, seed in pairs:
        for recipe in STUDY["recipes"]:
            evidence[recipe, arm, seed] = train_to(
                corpus, stats, work, download, release, device, recipe, arm, seed, first
            )
        if len({evidence[r, arm, seed]["initial"] for r in STUDY["recipes"]}) != 1:
            raise ValueError("Loss recipes started at different parameters")
    for seed in STUDY["seeds"]:
        if (
            len(
                {
                    evidence[r, a, seed]["questions_chain"]
                    for r in STUDY["recipes"]
                    for a in STUDY["arms"]
                }
            )
            != 1
        ):
            raise ValueError("Training sample exposure differed")

    def read_scores(recipe, step):
        return {
            (a, s): read_json(
                run_folder(work, recipe, a, s) / f"monitor-{step}" / "metrics.json"
            )
            for a, s in pairs
        }

    references = read_scores("original", 1000)
    decisions = {r: assess(read_scores(r, first), references) for r in STUDY["recipes"]}
    chosen = select(decisions)
    result = {
        "release": release,
        "initialization": "fresh",
        "evaluated_step": first,
        "choice": chosen,
        "at_3000": decisions,
        "status": (
            "stopped_protection"
            if chosen is None
            else "validation_passed"
            if decisions[chosen]["pass"]
            else "continue_selected_recipe"
        ),
    }
    json_file(work / "selection-3000.json", result)
    if chosen and not decisions[chosen]["pass"]:
        terminal = {}
        for arm, seed in pairs:
            terminal[arm, seed] = train_to(
                corpus,
                stats,
                work,
                download,
                release,
                device,
                chosen,
                arm,
                seed,
                STUDY["cap"],
            )
        for seed in STUDY["seeds"]:
            if len({terminal[a, seed]["questions_chain"] for a in STUDY["arms"]}) != 1:
                raise ValueError("Final arm exposures differ")
        final = assess(read_scores(chosen, STUDY["cap"]), references)
        result.update(
            evaluated_step=STUDY["cap"],
            at_cap=final,
            status="validation_passed" if final["pass"] else "stopped_at_cap",
        )
    json_file(work / "decision.json", result)
    download.mkdir(parents=True, exist_ok=True)
    json_file(download / "reconstruction-decision.json", result)
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=("matrix", "preflight", "prepare", "evaluate"),
        nargs="?",
        default="matrix",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("BABEL_DATA_ROOT", "/root/autodl-tmp/tqdata_2015")),
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("BABEL_CACHE", "/root/autodl-tmp/babel_state_v6")),
    )
    p.add_argument(
        "--work", type=Path, default=Path("/root/autodl-tmp/babel_reconstruction_fresh")
    )
    p.add_argument(
        "--download",
        type=Path,
        default=Path("/root/autodl-tmp/download/babel_reconstruction_fresh"),
    )
    p.add_argument("--arm", choices=STUDY["arms"])
    p.add_argument("--recipe", choices=STUDY["recipes"])
    p.add_argument("--seed", choices=STUDY["seeds"], type=int)
    args = p.parse_args()
    if args.action == "evaluate" and None in (args.arm, args.recipe, args.seed):
        p.error("evaluate requires --arm, --recipe and --seed")
    if args.action != "evaluate" and any(
        v is not None for v in (args.arm, args.recipe, args.seed)
    ):
        p.error("matrix and preflight run all registered arms and recipes")
    work = args.work.resolve()
    if work == args.cache.resolve() or args.download.resolve().is_relative_to(work):
        p.error("Use separate cache, run and export locations")
    release = release_id()
    with exclusive(work / ".matrix.lock"):
        corpus, stats = ready(args.data_root, args.cache)
        if args.action == "prepare":
            return
        device = setup_device()
        if args.action == "evaluate":
            folder = run_folder(work, args.recipe, args.arm, args.seed)
            fields = run_identity(release, args.recipe, args.arm, args.seed)
            record = read_json(folder / "run.json")
            if record["identity"] != fields or record["run"] != identity(fields):
                raise ValueError("Can only evaluate this study's own checkpoint")
            model, _, fingerprint = initialize(args.arm, args.seed, stats, device)
            if record["initial_parameter_sha256"] != fingerprint:
                raise ValueError("Foreign initialization")
            step, _ = load_checkpoint(folder, "last", model, None, record["run"])
            result = monitor(
                model, corpus, stats, work / "rechecks" / folder.name / f"step-{step}"
            )
            print(result["deployed"], flush=True)
            return
        preflight(corpus, stats, work, release, device)
        if args.action == "matrix":
            matrix(corpus, stats, work, args.download, release, device)


if __name__ == "__main__":
    main()
