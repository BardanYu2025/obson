"""Paired, fixed-budget continuation from identical path64 parents. CUDA operator entrypoint."""

import argparse
import hashlib
import os
import shutil
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from .adjacent import DeltaHead, backward_chains
from .assets import (
    environment,
    load_checkpoint,
    release_id,
    save_checkpoint,
    stage_export,
)
from .bank import frozen_parent, prepare_data, source_path, source_probe
from .common import ROOT, QUOTAS, digest, exclusive, identity, json_file, read_json
from .evaluate import evaluate, judgement
from .model import StateModel
from .objective import optimizer, update
from .scoring import verdict

DESIGN = read_json(ROOT / "configs/design.json")
PINS = read_json(ROOT / "configs/parents.json")
CHAINS = read_json(ROOT / "configs/chains.json")
REFERENCE = read_json(ROOT / "configs/parent_scores.json")
MODES = ("control", "delta")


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


def attach(model, seed, device):
    model.requires_grad_(True)
    opt = optimizer(model)
    torch.manual_seed(19323 + seed)
    width = model.encoder.terminal.numel() - (160 if model.arm == "P3" else 0)
    model.delta_head = DeltaHead(
        width, DESIGN["aux_width"], CHAINS["active"], CHAINS["fixed_normalized"]
    ).to(device)
    opt.add_param_group(
        {
            "params": model.delta_head.parameters(),
            "weight_decay": 0.01,
            "adjacent_head": True,
        }
    )
    return model, opt


def init(name, path, stats, device):
    model = frozen_parent(name, path, PINS[name], stats, device)
    return attach(model, int(name.split("-")[1]), device)


def chain_order(seed):
    order = np.random.default_rng([14377, seed]).permutation(len(CHAINS["fit"]))
    if len(order) != DESIGN["steps"] * DESIGN["chains_per_update"]:
        raise ValueError("Chain schedule does not cover the prescribed budget")
    return order.reshape(DESIGN["steps"], DESIGN["chains_per_update"])


def scales(device):
    return (
        torch.tensor(
            read_json(ROOT / "configs/path_scales.json")["sd"],
            dtype=torch.float64,
            device=device,
        ),
        torch.tensor(CHAINS["scales"], dtype=torch.float64, device=device),
    )


def step_once(
    model,
    opt,
    corpus,
    stats,
    seed,
    mode,
    step,
    order,
    path_scale,
    delta_scale,
    audit=False,
    quotas=QUOTAS,
):
    model.train()
    addresses = [CHAINS["fit"][int(i)] for i in order[step - 1]]

    def additional():
        return backward_chains(
            model,
            corpus,
            stats,
            addresses,
            delta_scale,
            mode == "delta",
            DESIGN["aux_coefficient"],
            audit,
        )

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
        path_scales=path_scale,
        adjacent_backward=additional,
        peak_lr=DESIGN["peak_lr"],
        aux_peak_lr=DESIGN["aux_peak_lr"],
    )
    if audit:
        norms = info["aux_terminal_gradient_norms"]
        if (
            not all(np.isfinite(norms))
            or ((max(norms) > 0) != (mode == "delta"))
            or not info["aux_head_gradient_norm"] > 0
        ):
            raise ValueError("Auxiliary gradient routing failed")
    return info, identity(
        [info["exposure"], info["description_horizon_minutes"], addresses]
    )


def preflight(name, parent, corpus, stats, work, device):
    seed = int(name.split("-")[1])
    order = chain_order(seed)
    path_scale, delta_scale = scales(device)
    trials = {}
    for mode in MODES:
        model, opt = init(name, parent, stats, device)
        if mode == "control":
            source_probe(model, corpus, stats, device, name)
        initial = fingerprint(model)
        info, exposure = step_once(
            model,
            opt,
            corpus,
            stats,
            seed,
            mode,
            1,
            order,
            path_scale,
            delta_scale,
            audit=True,
        )
        proof = {
            "initial": initial,
            "exposure": exposure,
            "encoder": fingerprint(model.encoder),
            "history": fingerprint(model.history),
            "delta_head": fingerprint(model.delta_head),
            "aux_gradient": info["aux_terminal_gradient_norms"],
        }
        with TemporaryDirectory(dir=work) as tmp:
            t = Path(tmp)
            rid = identity([name, mode, "disposable"])
            save_checkpoint(t, model, opt, 1, [], rid)
            after = fingerprint(model)
            _, next_exposure = step_once(
                model, opt, corpus, stats, seed, mode, 2, order, path_scale, delta_scale
            )
            continuous = fingerprint(model)
            del model, opt
            restored, opt = init(name, parent, stats, device)
            step, _ = load_checkpoint(t, "last", restored, opt, rid)
            if step != 1 or fingerprint(restored) != after or not opt.state:
                raise ValueError("CUDA checkpoint restore failed")
            _, resumed_exposure = step_once(
                restored,
                opt,
                corpus,
                stats,
                seed,
                mode,
                2,
                order,
                path_scale,
                delta_scale,
            )
            if next_exposure != resumed_exposure or fingerprint(restored) != continuous:
                raise ValueError(
                    "Restored next update differs from uninterrupted training"
                )
            proof["identical_resumed_update"] = True
            del restored, opt
        trials[mode] = proof
    left, right = (trials[k] for k in MODES)
    if (
        any(
            left[k] != right[k]
            for k in ("initial", "exposure", "history", "delta_head")
        )
        or left["encoder"] == right["encoder"]
    ):
        raise ValueError("First paired update was not isolated to the encoder")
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
    order = chain_order(seed)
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
    model, opt = init(name, parent, stats, device)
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
    path_scale, delta_scale = scales(device)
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
                model,
                opt,
                corpus,
                stats,
                seed,
                mode,
                step + 1,
                order,
                path_scale,
                delta_scale,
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
                        "aux_loss",
                        "aux_head_gradient_norm",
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
                    f"{name} {mode} {step}/{DESIGN['steps']}  local={info['aux_loss']:.4f}  base={info['loss']}",
                    flush=True,
                )
        if note_time() > 3600 * DESIGN["hours_per_run"]:
            raise TimeoutError("Final update exceeded budget")
    finally:
        store_clock()
    del opt
    score = evaluate(
        model, corpus, stats, DESIGN, CHAINS["decision"], delta_scale, folder
    )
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
    model, opt = attach(StateModel(arm, stats).to(device), int(seed), device)
    load_checkpoint(folder, "last", model, opt, meta["run"])
    result = evaluate(
        model, corpus, stats, DESIGN, CHAINS["decision"], scales(device)[1]
    )
    if result != read_json(folder / "scores.json"):
        raise ValueError("Restored scores differ")
    print("Restored final scores agree", flush=True)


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
        ("work", "BABEL_ADJACENT_WORK", "babel_adjacent_state"),
        ("download", "BABEL_ADJACENT_DOWNLOAD", "download/babel_adjacent_state"),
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
    with exclusive(args.work / ".matrix.lock"):
        active = None
        try:
            print("Checking four original step-5000 parents and data cache", flush=True)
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
                checks[name] = preflight(name, path, corpus, stats, args.work, device)
            json_file(args.work / "preflight.json", checks)
            if args.action == "preflight":
                return
            outcomes = {}
            detail = {}
            receipts = {}
            for name, path in parents.items():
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
                    receipts[name][mode] = {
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
                    scores["control"],
                    scores["delta"],
                    REFERENCE["scores"][name],
                    DESIGN,
                )
                detail[name] = {
                    "scores": scores,
                    "initial": c["initial"],
                    "exposure_chain": c["exposure_chain"],
                    "updates_per_run": x["step"],
                    "parent": REFERENCE["scores"][name],
                }
                print(name, outcomes[name], flush=True)
            result = {
                "release": release,
                **verdict(outcomes, DESIGN),
                "details": detail,
                "packages": receipts,
                "panel_sha256": digest(ROOT / "configs/panels.json.gz"),
                "chain_manifest_sha256": digest(ROOT / "configs/chains.json"),
            }
            result["all_delta_absolute_pass"] = result.pop("joint_all_absolute_pass")
            json_file(args.work / "decision.json", result)
            json_file(args.download / "adjacent-decision.json", result)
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
