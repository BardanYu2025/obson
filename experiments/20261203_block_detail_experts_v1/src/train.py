"""Paired, fixed-budget continuation from identical path64 parents. CUDA operator entrypoint."""

import argparse
import gc
import hashlib
import os
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from .experts import BlockExperts
from .assets import (
    environment,
    load_checkpoint,
    release_id,
    restore_package,
    save_checkpoint,
    stage_export,
)
from .bank import frozen_parent, prepare_data, source_path, source_probe
from .common import (
    ROOT,
    QUOTAS,
    atomic,
    digest,
    exclusive,
    identity,
    json_file,
    read_json,
)
from .evaluate import evaluate
from .model import StateModel
from .objective import optimizer, update
from .scoring import judgement, verdict

DESIGN = read_json(ROOT / "configs/design.json")
PINS = read_json(ROOT / "configs/parents.json")
PATH_SD = read_json(ROOT / "configs/path_scales.json")["sd"]
REFERENCE = read_json(ROOT / "configs/parent_scores.json")
MODES = ("fixed", "gated")


def device_setup():
    if not torch.cuda.is_available() or torch.version.cuda != "12.8":
        raise RuntimeError("Use the AutoDL CUDA 12.8 environment")
    for row in (ROOT / "requirements.lock").read_text().splitlines():
        pkg, pin = row.split("==")
        if pkg != "pytest" and version(pkg).split("+")[0] != pin:
            raise RuntimeError(f"Expected {row}")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


def fingerprint(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        a = v.detach().cpu().contiguous().numpy()
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def attach(model, seed, device, mode):
    torch.manual_seed(42753 + seed)
    model.history.detail = BlockExperts(
        model.encoder.terminal.numel(), mode, PATH_SD[3]
    ).to(device)
    model.requires_grad_(True)
    return model, optimizer(model)


def init(name, path, stats, device, mode):
    model = frozen_parent(name, path, PINS[name], stats, device)
    return attach(model, int(name.split("-")[1]), device, mode)


def step_once(model, opt, corpus, stats, seed, step, scale, quotas=QUOTAS):
    model.train()
    info = update(
        model,
        opt,
        corpus,
        stats,
        seed + DESIGN["fit_rng_offset"],
        step,
        DESIGN["steps"],
        quotas=quotas,
        microbatch=DESIGN["base_micro"],
        path_scales=scale,
        peak_lr=DESIGN["peak_lr"],
    )
    return info, identity([info["exposure"], info["description_horizon_minutes"]])


def preflight(name, parent, corpus, stats, work, device):
    seed = int(name.split("-")[1])
    scale = torch.tensor(PATH_SD, dtype=torch.float64, device=device)
    trials = {}
    for mode in MODES:
        model, opt = init(name, parent, stats, device, mode)
        initial = fingerprint(model)
        info, exposure = step_once(model, opt, corpus, stats, seed, 1, scale)
        if not info["path_slots"] or not all(v > 0 for v in info["grad_norms_E_D_A"]):
            raise ValueError("Missing multitask gradient or clean minute targets")

        def norm(module):
            return (
                sum(
                    float(p.grad.detach().double().square().sum())
                    for p in module.parameters()
                    if p.grad is not None
                )
                ** 0.5
            )

        detail = model.history.detail
        grad = [norm(m) for m in (detail.level, *detail.experts, detail.router)]
        if (
            not all(np.isfinite(grad))
            or min(grad[:3]) <= 0
            or (grad[3] > 0) != (mode == "gated")
        ):
            raise ValueError(
                "Incorrect first update gradients for level, experts or gate"
            )
        proof = {
            "initial": initial,
            "exposure": exposure,
            "first_loss": info["loss"],
            "level_experts_router_grad": grad,
            "public_state_bytes": model.encoder.terminal.numel() * 4,
            "parameter_count": sum(p.numel() for p in model.parameters()),
        }
        del detail
        with TemporaryDirectory(dir=work) as tmp:
            t = Path(tmp)
            rid = identity([name, mode, "disposable"])
            save_checkpoint(t, model, opt, 1, [], rid)
            _, bid = step_once(model, opt, corpus, stats, seed, 2, scale)
            expected = fingerprint(model)
            del model, opt
            model, opt = init(name, parent, stats, device, mode)
            step, _ = load_checkpoint(t, "last", model, opt, rid)
            if step != 1 or not opt.state:
                raise ValueError("Failed to recover optimizer")
            _, again = step_once(model, opt, corpus, stats, seed, 2, scale)
            if again != bid or fingerprint(model) != expected:
                raise ValueError("Restored next update differs")
            del model, opt
        proof["identical_resumed_update"] = True
        trials[mode] = proof
    if any(
        trials["fixed"][k] != trials["gated"][k]
        for k in ("initial", "exposure", "first_loss", "parameter_count")
    ):
        raise ValueError("Paired sources, tasks, size or initial predictions differ")
    return trials


def verify_stage(folder):
    complete = read_json(folder / "complete.json")
    for name, sha in complete["files"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"Damaged run artifact {name}")
    entry = read_json(folder / "checkpoints.json")["last"]
    if (
        entry["step"] != DESIGN["steps"]
        or digest(folder / entry["path"]) != entry["sha256"]
    ):
        raise ValueError("Wrong final checkpoint")
    return complete


def run(name, mode, parent, corpus, stats, folder, download, release, proof, device):
    seed = int(name.split("-")[1])
    folder.mkdir(parents=True, exist_ok=True)
    rid = identity([name, mode, PINS[name], release, DESIGN])
    meta = {
        "run": rid,
        "release": release,
        "source": name,
        "parent_sha256": PINS[name]["checkpoint"]["sha256"],
        "mode": mode,
        "initial": proof[mode]["initial"],
        "environment": environment(),
    }
    if (folder / "run.json").exists():
        if read_json(folder / "run.json") != meta:
            raise ValueError("Resume environment or run identity differs")
    elif any(folder.iterdir()):
        raise ValueError("Unidentified run directory")
    else:
        json_file(folder / "run.json", meta)
    if (folder / "complete.json").is_file():
        complete = verify_stage(folder)
        if complete["run"] != rid:
            raise ValueError("Wrong completed run")
        stage_export(folder, download, "complete.json")
        return complete
    json_file(folder / "preflight.json", proof)
    model, opt = init(name, parent, stats, device, mode)
    if fingerprint(model) != meta["initial"]:
        raise ValueError("Initial state mismatch")
    step, trace = 0, []
    if (folder / "checkpoints.json").is_file():
        step, trace = load_checkpoint(folder, "last", model, opt, rid)
    if not 0 <= step <= DESIGN["steps"] or len(trace) != step:
        raise ValueError("Invalid checkpoint progress")
    clock = folder / "clock.json"
    elapsed = read_json(clock)["seconds"] if clock.exists() else 0
    chain = trace[-1]["chain"] if trace else ""
    path_scale = torch.tensor(PATH_SD, dtype=torch.float64, device=device)
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def note_time():
        return elapsed + time.monotonic() - started

    def store_clock():
        json_file(clock, {"seconds": note_time()})

    try:
        while step < DESIGN["steps"]:
            if note_time() > 3600 * DESIGN["hours_per_run"]:
                raise TimeoutError("Continuation budget exhausted")
            if (
                step % DESIGN["save_every"] == 0
                and min(
                    shutil.disk_usage(folder).free, shutil.disk_usage(download).free
                )
                < 2 * 2**30
            ):
                raise OSError("Less than 2 GiB free")
            info, batch_id = step_once(
                model, opt, corpus, stats, seed, step + 1, path_scale
            )
            step += 1
            chain = identity([chain, batch_id])
            trace.append(
                {
                    k: info[k]
                    for k in (
                        "step",
                        "lr",
                        "loss",
                        "description_counts",
                        "path_auxiliary",
                        "grad_norms_E_D_A",
                    )
                }
                | {"chain": chain}
            )
            if step % DESIGN["save_every"] == 0 or step == DESIGN["steps"]:
                save_checkpoint(folder, model, opt, step, trace, rid)
                store_clock()
                print(
                    f"{name} {mode} {step}/{DESIGN['steps']}  base={info['loss']}",
                    flush=True,
                )
        if note_time() > 3600 * DESIGN["hours_per_run"]:
            raise TimeoutError("Final update exceeded budget")
    finally:
        store_clock()
    del opt
    score = evaluate(model, corpus, stats, DESIGN, folder)
    json_file(folder / "scores.json", score)
    if (
        sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        > DESIGN["disk_gib_per_run"] * 2**30
    ):
        raise OSError("Run disk cap exceeded")
    files = [
        "run.json",
        "clock.json",
        "preflight.json",
        "checkpoints.json",
        "scores.json",
        "endpoint-evidence.npz",
    ]
    complete = {
        "run": rid,
        "step": step,
        "exposure_chain": chain,
        "initial": meta["initial"],
        "seconds_training": read_json(clock)["seconds"],
        "peak_bytes_this_process": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
        "files": {n: digest(folder / n) for n in files},
    }
    json_file(folder / "complete.json", complete)
    verify_stage(folder)
    stage_export(folder, download, "complete.json")
    return complete


def replay(folder, corpus, stats, device):
    meta = read_json(folder / "run.json")
    c = verify_stage(folder)
    if (
        meta["release"]["release_sha256"]
        != release_id(published=False)["release_sha256"]
        or meta["run"] != c["run"]
    ):
        raise ValueError("Replay release or run mismatch")
    arm, seed = meta["source"].split("-")
    model, opt = attach(
        StateModel(arm, stats).to(device), int(seed), device, meta["mode"]
    )
    load_checkpoint(folder, "last", model, opt, meta["run"])
    result = evaluate(model, corpus, stats, DESIGN)
    if result != read_json(folder / "scores.json"):
        raise ValueError("Restored scores differ")
    print("Restored final scores agree", flush=True)


def launch_replay(restored, cache, raw):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "replay",
            "--run-dir",
            str(restored / "run"),
            "--cache",
            str(cache.resolve()),
            "--data-root",
            str(raw.resolve()),
        ],
        cwd=restored / "experiment",
        env=env,
        check=True,
    )


def confirm_archive(folder, receipt, work, cache, raw):
    marker = folder / "clean-restore.json"
    proof = {
        "package_sha256": receipt["verified_sha256"],
        "complete_sha256": digest(folder / "complete.json"),
        "environment": environment(),
    }
    if marker.exists() and read_json(marker) == proof:
        return proof
    with TemporaryDirectory(prefix=".expert-replay-", dir=work) as tmp:
        restored = restore_package(Path(receipt["file"]), Path(tmp) / "restored")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        launch_replay(restored, cache, raw)
    json_file(marker, proof)
    return proof


def export_prices(work, download):
    """Small numerical panel for review without fetching any neural checkpoints."""
    arrays = {}
    for source in DESIGN["sources"]:
        for mode in ("parent", *MODES):
            folder = (
                work / "parents" / source
                if mode == "parent"
                else work / "runs" / (source + "-" + mode)
            )
            with np.load(folder / "endpoint-evidence.npz", allow_pickle=False) as saved:
                for k in (
                    "truth",
                    "source",
                    "row",
                    "endpoint_minute",
                    "wall",
                    "week",
                    "tick",
                    "anchor",
                ):
                    if k in arrays:
                        np.testing.assert_array_equal(arrays[k], saved[k])
                    else:
                        arrays[k] = saved[k]
                arrays[source + "-" + mode] = saved["post"]
                if mode == "gated":
                    arrays[source + "-static-gate"] = saved["static_gate_post"]
                if mode != "parent":
                    arrays[source + "-" + mode + "-gate"] = saved["gate"]
    target = download / "expert-prices.npz"
    with atomic(target) as tmp, tmp.open("wb") as out:
        np.savez_compressed(out, **arrays)
    return {
        "name": target.name,
        "bytes": target.stat().st_size,
        "sha256": digest(target),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["matrix", "preflight", "replay"])
    parser.add_argument("--run-dir", type=Path)
    for arg, env, default in [
        ("data-root", "BABEL_DATA_ROOT", "tqdata_2015"),
        ("cache", "BABEL_CACHE", "babel_state_v6"),
        ("previous", "BABEL_PREVIOUS", "babel_reconstruction_fresh"),
        (
            "parent-download",
            "BABEL_PARENT_DOWNLOAD",
            "download/babel_reconstruction_fresh",
        ),
        ("work", "BABEL_EXPERT_WORK", "/root/babel-block-experts/work"),
        ("download", "BABEL_EXPERT_DOWNLOAD", "/root/babel-block-experts/download"),
    ]:
        parser.add_argument(
            "--" + arg,
            type=Path,
            default=Path(os.getenv(env, str(Path("/root/autodl-tmp") / default))),
        )
    args = parser.parse_args()
    device = device_setup()
    if args.action == "replay":
        if args.run_dir is None:
            parser.error("replay needs --run-dir pointing to restored run/")
        release_id(published=False)
        corpus, stats = prepare_data(args.cache, args.data_root)
        replay(args.run_dir, corpus, stats, device)
        return
    release = release_id()
    paths = [
        p.resolve()
        for p in (
            args.work,
            args.download,
            args.cache,
            args.data_root,
            args.previous,
            args.parent_download,
        )
    ]
    if any(
        a.is_relative_to(b) or b.is_relative_to(a)
        for i, a in enumerate(paths[:2])
        for b in paths[i + 1 :]
    ):
        parser.error(
            "Run and export directories must be separate from all inputs and each other"
        )
    args.download.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    for directory in (args.work, args.download):
        print(
            f"{directory}: {shutil.disk_usage(directory).free / 2**30:.1f} GiB free",
            flush=True,
        )
    with exclusive(args.work / ".matrix.lock"):
        active = None
        try:
            print(
                "Checking two original P3 step-5000 parents and data cache", flush=True
            )
            parents = {
                name: source_path(
                    name,
                    PINS[name],
                    args.previous,
                    args.parent_download,
                    args.work / "inputs",
                )
                for name in DESIGN["sources"]
            }
            corpus, stats = prepare_data(args.cache, args.data_root)
            checks = {}
            for name, path in parents.items():
                print("CUDA preflight", name, flush=True)
                bare = frozen_parent(name, path, PINS[name], stats, device)
                source_probe(bare, corpus, stats, device, name)
                del bare
                checks[name] = preflight(name, path, corpus, stats, args.work, device)
            json_file(args.work / "preflight.json", checks)
            if args.action == "preflight":
                return
            outcomes = {}
            detail = {}
            receipts = {}
            for name, path in parents.items():
                print("Scoring original parent", name, flush=True)
                bare = frozen_parent(name, path, PINS[name], stats, device)
                parent_score = evaluate(
                    bare, corpus, stats, DESIGN, args.work / "parents" / name
                )
                del bare
                historical = REFERENCE["scores"][name]
                if abs(parent_score["post"]["hits"] - historical["hits"]) > max(
                    2, historical["turns"] * 0.001
                ):
                    raise ValueError("Parent differs from archived development readout")
                stages = {}
                scores = {}
                receipts[name] = {}
                for mode in MODES:
                    active = args.work / "runs" / f"{name}-{mode}"
                    print("Training", active.name, flush=True)
                    stages[mode] = run(
                        name,
                        mode,
                        path,
                        corpus,
                        stats,
                        active,
                        args.download,
                        release,
                        checks[name],
                        device,
                    )
                    scores[mode] = read_json(active / "scores.json")
                    receipt = read_json(active / "export-receipt.json")
                    print("Checking clean package replay", active.name, flush=True)
                    restored = confirm_archive(
                        active, receipt, args.work, args.cache, args.data_root
                    )
                    receipts[name][mode] = {
                        "restored_scores_match": True,
                        "restored_completion_sha256": restored["complete_sha256"],
                        "file": Path(receipt["file"]).name,
                        "sha256": receipt["verified_sha256"],
                    }
                c, x = stages.values()
                if (
                    c["initial"] != x["initial"]
                    or c["exposure_chain"] != x["exposure_chain"]
                ):
                    raise ValueError("Unmatched continued training")
                outcomes[name] = judgement(
                    scores["fixed"], scores["gated"], parent_score, DESIGN
                )
                detail[name] = {
                    "scores": scores,
                    "initial": c["initial"],
                    "exposure_chain": c["exposure_chain"],
                    "updates_per_run": x["step"],
                    "parent": parent_score,
                }
                print(name, outcomes[name], flush=True)
            result = {
                "release": release,
                **verdict(outcomes, DESIGN),
                "details": detail,
                "packages": receipts,
                "prices": export_prices(args.work, args.download),
                "panel_sha256": digest(ROOT / "configs/panels.json.gz"),
            }
            json_file(args.work / "decision.json", result)
            json_file(args.download / "expert-decision.json", result)
            print(result["decision"], flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            marker = f"interruption-{time.time_ns()}.json"
            failure = {
                "release": release,
                "run": active.name if active else None,
                "error": f"{type(exc).__name__}: {exc}",
            }
            try:
                json_file(args.download / marker, failure)
                if (
                    active
                    and (active / "checkpoints.json").exists()
                    and not (active / "complete.json").exists()
                ):
                    json_file(active / marker, failure)
                    stage_export(
                        active, args.download, marker, "interruption-receipt.json"
                    )
            except Exception as inner:
                print(f"Failure export incomplete: {inner}", flush=True)
            raise


if __name__ == "__main__":
    main()
