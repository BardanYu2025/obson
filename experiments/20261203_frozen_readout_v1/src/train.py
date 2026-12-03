"""User-operated CUDA matrix. Only the two fresh minute readouts have optimizers."""

import argparse
import hashlib
import math
import os
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .assets import (
    environment,
    load_checkpoint,
    release_id,
    save_checkpoint,
    stage_export,
)
from .bank import banks, frozen_parent, prepare_data, source_path, source_probe
from .common import ROOT, atomic, digest, exclusive, identity, json_file, read_json
from .readout import PathReadout, price_paths, reconstruction_loss
from .scoring import assess, metrics, verdict

DESIGN = read_json(ROOT / "configs/design.json")
PINS = read_json(ROOT / "configs/parents.json")


def tensor_hash(mapping):
    h = hashlib.sha256()
    for name, t in sorted(mapping.items()):
        a = t.detach().cpu().contiguous().numpy()
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def setup():
    if not torch.cuda.is_available() or torch.version.cuda != "12.8":
        raise RuntimeError("Use the AutoDL PyTorch CUDA 12.8 environment")
    for line in (ROOT / "requirements.lock").read_text().splitlines():
        pkg, pin = line.split("==")
        if pkg != "pytest" and version(pkg).split("+")[0] != pin:
            raise RuntimeError(f"Expected {pkg}=={pin}")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


def locked_record(path, fields):
    if path.exists():
        if read_json(path) != fields:
            raise ValueError(f"Wrong previous identity: {path}")
    else:
        json_file(path, fields)


def make_head(parent, mode, design, device):
    torch.manual_seed(design["head_seed"])
    return PathReadout(parent.encoder.terminal.numel(), design["head_width"], mode).to(
        device
    )


def order_for_epoch(epoch, design):
    rng = np.random.default_rng(np.random.SeedSequence([design["order_seed"], epoch]))
    return rng.permutation(design["fit_windows"])


def rate(step, design):
    warm = design["warmup"]
    if step <= warm:
        return design["lr"] * step / warm
    f = design["end_lr_ratio"]
    return design["lr"] * (
        f
        + (1 - f)
        * (1 + math.cos(math.pi * (step - warm) / (design["steps"] - warm)))
        / 2
    )


def fit(parent, mode, bank, folder, pair_key, design, device):
    n = len(bank["state"])
    batch = design["batch"]
    if n != design["fit_windows"] or n % batch:
        raise ValueError("Unmatched training exposure")
    head = make_head(parent, mode, design, device)
    opt = torch.optim.AdamW(
        head.parameters(),
        lr=design["lr"],
        weight_decay=design["weight_decay"],
        foreach=False,
    )
    initial = tensor_hash(head.state_dict())
    rid = identity([pair_key, mode, initial])
    folder.mkdir(parents=True, exist_ok=True)
    locked_record(
        folder / "run.json",
        {"run": rid, "mode": mode, "initial": initial, "pair": pair_key},
    )
    step, trace = 0, []
    if (folder / "checkpoints.json").exists():
        step, trace = load_checkpoint(folder, "last", head, opt, rid)
    if not 0 <= step <= design["steps"]:
        raise ValueError("Invalid head checkpoint step")
    scale = torch.tensor(
        read_json(ROOT / "configs/path_scales.json")["sd"],
        dtype=torch.float64,
        device=device,
    )
    clock = folder / "clock.json"
    elapsed = read_json(clock)["seconds"] if clock.exists() else 0
    if elapsed > design["head_hours"] * 3600:
        raise TimeoutError("Head time cap reached")
    if step == design["steps"]:
        if not trace or trace[-1]["step"] != step:
            raise ValueError("Final head trace missing")
        json_file(
            folder / "exposure.json",
            {
                "chain": trace[-1]["exposure_chain"],
                "updates": step,
                "examples": step * batch,
            },
        )
        return head.eval(), initial
    started = time.monotonic()
    epoch = -1
    chain = trace[-1]["exposure_chain"] if trace else ""
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def clock_record():
        peak = (
            torch.cuda.max_memory_allocated(device)
            if torch.device(device).type == "cuda"
            else 0
        )
        return {
            "seconds": elapsed + time.monotonic() - started,
            "peak_device_bytes": max(peak, previous_peak),
        }

    previous_peak = (
        read_json(clock).get("peak_device_bytes", 0) if clock.exists() else 0
    )
    try:
        while step < design["steps"]:
            if elapsed + time.monotonic() - started > design["head_hours"] * 3600:
                raise TimeoutError("Head time cap reached")
            epoch_now, offset = divmod(step, n // batch)
            if epoch != epoch_now:
                epoch = epoch_now
                order = order_for_epoch(epoch, design)
            ix = order[offset * batch : (offset + 1) * batch]
            state, q, wall, truth, anchor = (
                bank[k][ix].to(device)
                for k in ("state", "query", "wall", "truth", "anchor")
            )
            opt.zero_grad(set_to_none=True)
            deployed, _ = price_paths(parent, head, state, q, wall)
            loss = reconstruction_loss(deployed, truth, anchor, wall, scale)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                head.parameters(), design["clip"], error_if_nonfinite=True
            )
            step += 1
            for g in opt.param_groups:
                g["lr"] = rate(step, design)
            opt.step()
            chain = identity([chain, step, ix.tolist()])
            if step % design["save_every"] == 0 or step == design["steps"]:
                trace.append(
                    {
                        "step": step,
                        "lr": rate(step, design),
                        "loss": loss.item(),
                        "grad_norm": norm.item(),
                        "exposure_chain": chain,
                    }
                )
                save_checkpoint(folder, head, opt, step, trace, rid)
                json_file(clock, clock_record())
                print(
                    f"{folder.parent.name} {mode} {step}/{design['steps']} loss={loss.item():.4f}",
                    flush=True,
                )
        if elapsed + time.monotonic() - started > design["head_hours"] * 3600:
            raise TimeoutError("Head time cap reached at final checkpoint")
    finally:
        json_file(clock, clock_record())
    json_file(
        folder / "exposure.json",
        {"chain": chain, "updates": step, "examples": step * batch},
    )
    return head.eval(), initial


@torch.no_grad()
def describe(parent, states, device):
    return torch.cat(
        [
            parent.describe(parent.condition(z.to(device))).cpu()
            for z in states.split(32)
        ]
    )


@torch.no_grad()
def evaluate(parent, heads, bank, device, design, save_to=None):
    truth, wall, anchor, tick, week = (
        bank[k].cpu().numpy() for k in ("truth", "wall", "anchor", "tick", "week")
    )
    results = {}
    records = {}
    for mode, head in {"source": parent.history, **heads}.items():
        post, pre = [], []
        for start in range(0, len(truth), 32):
            z, q, w = (
                bank[k][start : start + 32].to(device)
                for k in ("state", "query", "wall")
            )
            a, b = price_paths(parent, head, z, q, w)
            post.append(a.cpu().numpy())
            pre.append(b.cpu().numpy())
        results[mode] = {}
        for stage, chunks in (("post", post), ("pre", pre)):
            px = anchor[:, None, None] * np.exp(np.concatenate(chunks))
            results[mode][stage] = metrics(px, truth, wall, anchor, tick, week, design)
            if save_to:
                records[f"{mode}_{stage}"] = px
    if save_to:
        with atomic(save_to) as tmp, tmp.open("wb") as stream:
            np.savez_compressed(
                stream,
                truth=truth,
                wall=wall,
                week=week,
                anchor=anchor,
                tick=tick,
                **records,
            )
    return results


def torch_save(path, obj):
    with atomic(path) as tmp:
        torch.save(obj, tmp)


def verify_pair(folder):
    marker = read_json(folder / "complete.json")
    for name, sha in marker["files"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"Completed pair damaged: {name}")
    for mode in DESIGN["head_types"]:
        index = read_json(folder / mode / "checkpoints.json")["last"]
        if (
            index["step"] != DESIGN["steps"]
            or digest(folder / mode / index["path"]) != index["sha256"]
        ):
            raise ValueError("Completed head damaged")
    return marker


def device_trial(parent, corpus, stats, name, folder, device):
    from .bank import encode_chunk
    import gzip
    import json
    from tempfile import TemporaryDirectory

    panel = json.loads(gzip.decompress((ROOT / "configs/panels.json.gz").read_bytes()))
    n = DESIGN["encode_batch"]
    sample = encode_chunk(parent, corpus, stats, panel["fit"][:n], 0, {}, n)
    bank = {k: torch.from_numpy(v) for k, v in sample.items()}
    trial = {
        **DESIGN,
        "fit_windows": n,
        "batch": n,
        "steps": 1,
        "warmup": 1,
        "save_every": 1,
    }
    receipt = {}
    with TemporaryDirectory(dir=folder) as tmp:
        for mode in DESIGN["head_types"]:
            path = Path(tmp) / mode
            head, initial = fit(parent, mode, bank, path, "disposable", trial, device)
            restored = make_head(parent, mode, trial, device)
            step, _ = load_checkpoint(
                path, "last", restored, None, read_json(path / "run.json")["run"]
            )
            if (
                step != 1
                or tensor_hash(head.state_dict()) != tensor_hash(restored.state_dict())
                or initial == tensor_hash(head.state_dict())
            ):
                raise ValueError("Disposable CUDA update/restore failed")
            receipt[mode] = {"initial": initial, "step": step}
    if receipt["joint"]["initial"] != receipt["point"]["initial"]:
        raise ValueError("Unmatched disposable initialization")
    return receipt


def run_pair(
    name,
    parent_path,
    corpus,
    stats,
    work,
    download,
    release,
    device,
    preflight_only=False,
    checked=None,
):
    pin = PINS[name]
    folder = work / "pairs" / name
    folder.mkdir(parents=True, exist_ok=True)
    key = identity([release, name, pin, DESIGN])
    locked_record(
        folder / "identity.json",
        {
            "key": key,
            "source": name,
            "parent": pin,
            "release": release,
            "environment": environment(),
        },
    )
    if not preflight_only and (folder / "complete.json").exists():
        marker = verify_pair(folder)
        if marker["key"] != key:
            raise ValueError("Completed pair release mismatch")
        stage_export(folder, download, "complete.json")
        return marker["result"]
    parent = frozen_parent(name, parent_path, pin, stats, device)
    original = tensor_hash(parent.state_dict())
    if preflight_only:
        source_probe(parent, corpus, stats, device, name)
        trials = device_trial(parent, corpus, stats, name, folder, device)
        if tensor_hash(parent.state_dict()) != original:
            raise ValueError("Preflight altered frozen state")
        return {
            "key": key,
            "source": name,
            "state_model_sha256": original,
            "old_probe_windows": 4,
            "cuda_tests": trials,
        }
    proof = checked
    if not proof or proof["key"] != key or proof["state_model_sha256"] != original:
        raise ValueError("Missing or mismatched preflight")
    json_file(folder / "preflight.json", proof)
    if (
        shutil.disk_usage(folder).free < 2 * 2**30
        or shutil.disk_usage(download).free < 2 * 2**30
    ):
        raise OSError("Less than 2 GiB free for this stage")
    frozen = folder / "frozen.pt"
    if not frozen.exists():
        torch_save(frozen, parent.state_dict())
    elif (
        tensor_hash(torch.load(frozen, map_location="cpu", weights_only=True))
        != original
    ):
        raise ValueError("Packaged parent weights differ from source")
    data = banks(parent, corpus, stats, name, work / "banks" / name, key, DESIGN)
    fit_bank, decision_bank = data["fit"], data["decision"]
    description = describe(parent, decision_bank["state"], device)
    if not torch.isfinite(description).all():
        raise ValueError("Nonfinite frozen description")
    heads = {}
    initials = []
    for mode in DESIGN["head_types"]:
        heads[mode], init = fit(
            parent, mode, fit_bank, folder / mode, key, DESIGN, device
        )
        initials.append(init)
    if (
        len(set(initials)) != 1
        or tensor_hash(parent.state_dict()) != original
        or not torch.equal(
            description, describe(parent, decision_bank["state"], device)
        )
    ):
        raise ValueError("Head initialization, parent weights or description changed")
    exposures = [
        read_json(folder / mode / "exposure.json") for mode in DESIGN["head_types"]
    ]
    if exposures[0] != exposures[1]:
        raise ValueError("Head training addresses diverged")
    scores = evaluate(
        parent, heads, decision_bank, device, DESIGN, folder / "prices.npz"
    )
    result = assess({m: s["post"] for m, s in scores.items()}, DESIGN)
    json_file(folder / "scores.json", scores)
    torch_save(folder / "decision-bank.pt", decision_bank)
    json_file(
        folder / "freeze.json",
        {
            "parent_state_sha256": original,
            "identical_head_init_sha256": initials[0],
            "paired_exposure": exposures[0],
            "fit_state_sha256": tensor_hash({"z": fit_bank["state"]}),
            "params_per_head": {
                mode: sum(p.numel() for p in head.parameters())
                for mode, head in heads.items()
            },
            "decision_state_sha256": tensor_hash({"z": decision_bank["state"]}),
            "description_sha256": tensor_hash({"description": description}),
            "identical_description": True,
        },
    )
    if (
        sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        > DESIGN["pair_disk_gib"] * 2**30
    ):
        raise OSError("Frozen pair exceeds the registered disk cap")
    names = [
        "preflight.json",
        "identity.json",
        "frozen.pt",
        "decision-bank.pt",
        "prices.npz",
        "scores.json",
        "freeze.json",
    ]
    names.extend(
        f"{mode}/{n}"
        for mode in heads
        for n in ("checkpoints.json", "run.json", "exposure.json", "clock.json")
    )
    json_file(
        folder / "complete.json",
        {"key": key, "result": result, "files": {n: digest(folder / n) for n in names}},
    )
    verify_pair(folder)
    stage_export(folder, download, "complete.json")
    print(f"{name}: {result}", flush=True)
    return result


def replay(folder, device):
    marker = verify_pair(folder)
    info = read_json(folder / "identity.json")
    if (
        info["release"]["release_sha256"]
        != release_id(published=False)["release_sha256"]
    ):
        raise ValueError("Restored pair uses a different release")
    stats = {
        k: np.array(v)
        for k, v in read_json(ROOT / "configs/fit_scales.json")["scales"].items()
    }
    from .model import StateModel

    parent = StateModel(info["source"].split("-")[0], stats)
    parent.load_state_dict(
        torch.load(folder / "frozen.pt", map_location="cpu", weights_only=True)
    )
    parent.requires_grad_(False).eval().to(device)
    bank = torch.load(
        folder / "decision-bank.pt", map_location="cpu", weights_only=True
    )
    heads = {}
    for mode in DESIGN["head_types"]:
        head = make_head(parent, mode, DESIGN, device)
        load_checkpoint(
            folder / mode,
            "last",
            head,
            None,
            read_json(folder / mode / "run.json")["run"],
        )
        heads[mode] = head.eval()
    scores = evaluate(parent, heads, bank, device, DESIGN)
    result = assess({m: s["post"] for m, s in scores.items()}, DESIGN)
    if scores != read_json(folder / "scores.json") or result != marker["result"]:
        raise ValueError(
            "Restored scores differ: replay in original deterministic environment"
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["matrix", "preflight", "replay"])
    parser.add_argument("--pair-dir", type=Path)
    for arg, env, default in [
        ("cache", "BABEL_CACHE", "babel_state_v6"),
        ("data-root", "BABEL_DATA_ROOT", "tqdata_2015"),
        ("previous", "BABEL_PREVIOUS", "babel_reconstruction_fresh"),
        (
            "parent-download",
            "BABEL_PARENT_DOWNLOAD",
            "download/babel_reconstruction_fresh",
        ),
        ("work", "BABEL_READOUT_WORK", "babel_frozen_readout"),
        ("download", "BABEL_READOUT_DOWNLOAD", "download/babel_frozen_readout"),
    ]:
        parser.add_argument(
            "--" + arg,
            type=Path,
            default=Path(os.getenv(env, str(Path("/root/autodl-tmp") / default))),
        )
    args = parser.parse_args()
    device = setup()
    if args.action == "replay":
        if args.pair_dir is None:
            parser.error("replay needs --pair-dir pointing at restored run/")
        print(replay(args.pair_dir, device))
        return
    release = release_id()
    roots = [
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
        for i, a in enumerate(roots[:2])
        for b in roots[i + 1 :]
    ):
        parser.error(
            "New workspace and downloads must be separate from each other and from inputs"
        )
    args.download.mkdir(parents=True, exist_ok=True)
    with exclusive(args.work / ".matrix.lock"):
        stage, active = "inputs", None
        try:
            print("Checking four pinned step-5000 checkpoints", flush=True)
            inputs = {
                n: source_path(
                    n,
                    PINS[n],
                    args.previous,
                    args.parent_download,
                    args.work / "inputs",
                )
                for n in DESIGN["sources"]
            }
            stage = "data"
            print(
                "Verifying the data catalogue, cache and fit-period scales", flush=True
            )
            corpus, stats = prepare_data(args.cache, args.data_root)
            stage = "preflight"
            checked = {}
            for active in DESIGN["sources"]:
                print(f"Preflight {active}", flush=True)
                checked[active] = run_pair(
                    active,
                    inputs[active],
                    corpus,
                    stats,
                    args.work,
                    args.download,
                    release,
                    device,
                    preflight_only=True,
                )
            json_file(args.work / "preflight.json", checked)
            if args.action == "preflight":
                return
            stage = "fit_and_score"
            results, scores, packages, paired_inputs = {}, {}, {}, {}
            for active in DESIGN["sources"]:
                print(f"Readout comparison {active}", flush=True)
                results[active] = run_pair(
                    active,
                    inputs[active],
                    corpus,
                    stats,
                    args.work,
                    args.download,
                    release,
                    device,
                    checked=checked[active],
                )
                folder = args.work / "pairs" / active
                scores[active] = read_json(folder / "scores.json")
                paired_inputs[active] = read_json(folder / "freeze.json")
                proof = read_json(folder / "export-receipt.json")
                packages[active] = {
                    "file": Path(proof["file"]).name,
                    "sha256": proof["verified_sha256"],
                }
            stage, active = "final", None
            final = {
                "release": release,
                **verdict(results, DESIGN),
                "scores_by_source": scores,
                "frozen_inputs": paired_inputs,
                "packages": packages,
                "decision_panel_sha256": digest(ROOT / "configs/panels.json.gz"),
            }
            json_file(args.work / "decision.json", final)
            json_file(args.download / "readout-decision.json", final)
            print(final["decision"], flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            failure = {
                "status": "interrupted",
                "stage": stage,
                "source": active,
                "release": release,
                "error": f"{type(exc).__name__}: {exc}",
            }
            try:
                folder = args.work / "pairs" / active if active else None
                if folder and folder.is_dir():
                    failure["last_saved_steps"] = {
                        mode: read_json(index)["last"]["step"]
                        for mode in DESIGN["head_types"]
                        if (index := folder / mode / "checkpoints.json").is_file()
                    }
                stamp = f"interruption-{time.time_ns()}.json"
                json_file(args.download / stamp, failure)
                if (
                    folder
                    and folder.is_dir()
                    and failure.get("last_saved_steps")
                    and not (folder / "complete.json").exists()
                ):
                    json_file(folder / stamp, failure)
                    stage_export(
                        folder,
                        args.download,
                        stamp,
                        receipt_name="last-interruption-receipt.json",
                    )
            except Exception as export_error:
                print(
                    f"Could not finish interruption export: {export_error}", flush=True
                )
            raise


if __name__ == "__main__":
    main()
