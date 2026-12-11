"""CUDA-only training and a recoverable, content-bound checkpoint chain."""

import gc
import json
import math
import shutil
import time
import tempfile
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

import torch
from .common import DESIGN, ROOT, atomic, save_json, sha
from .budget import check_next_block, training_steps
from .data import exposure_digest
from .prices import batch
from .loss import LABELS
from .joint import training_batch, state_values, task_backward, replay_encoder
from .gradients import GradientAudit, TrainingInstability, stability_check
from .model import Learner
from .inference import reconstruct
from .package import witness, auxiliary_witness
from .score import metrics, score


def device_setup():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This release requires a BF16-capable CUDA GPU")
    dev = torch.device("cuda", torch.cuda.current_device())
    total = torch.cuda.get_device_properties(dev).total_memory
    limit = min(DESIGN["allocator_gib"] * (1 << 30), int(0.90 * total))
    torch.cuda.set_per_process_memory_fraction(limit / total, dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    print(
        f"CUDA {torch.cuda.get_device_name(dev)} ({dev}), {total / 2**30:.1f} GiB; allocator cap {limit / 2**30:.1f} GiB",
        flush=True,
    )
    return dev


def init(seed, device, arm="local", loss_weights=None):
    torch.manual_seed(seed)
    net = Learner(arm=arm, loss_weights=loss_weights).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=DESIGN["lr"], betas=(0.9, 0.95), weight_decay=0.05
    )
    net.stability = {}
    return net, opt


def update(
    net,
    opt,
    market,
    step,
    micro,
    device,
    audit=False,
    addresses=None,
    *,
    target_steps=None,
    learning_rate=None,
):
    if addresses is None:
        addresses = market.training(step)
    horizon = DESIGN["updates"] if target_steps is None else target_steps
    warm = DESIGN["warmup"]
    frac = max(0.0, (step - warm) / (horizon - warm))
    lr = (
        DESIGN["lr"]
        * min(1.0, step / warm)
        * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    )
    opt.param_groups[0]["lr"] = lr if learning_rate is None else learning_rate
    opt.zero_grad(set_to_none=True)
    total = torch.zeros(len(LABELS), device=device)
    inspector = GradientAudit(net) if audit else None
    b = training_batch(market, addresses, step, device)
    chunk = 2 * micro
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
        cache_enabled=False,
    ):
        states = state_values(net, b, chunk)
        combined_state_grad = torch.zeros_like(states)
        for task in range(len(LABELS)):
            if inspector is not None:
                opt.zero_grad(set_to_none=True)
            value, sg = task_backward(
                net,
                b,
                states,
                task,
                net.loss_weights[task],
                chunk,
                replay=inspector is not None,
            )
            total[task] = value
            combined_state_grad += sg
            if inspector is not None:
                inspector.capture_existing(task, sg)
        if inspector is not None:
            inspector.combine()
        else:
            replay_encoder(net, b, states, combined_state_grad, chunk)
    if inspector is not None:
        inspector.before_step()
    try:
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), DESIGN["clip"], error_if_nonfinite=True
            )
        )
    except torch.OutOfMemoryError:
        raise
    except RuntimeError as error:
        raise TrainingInstability(
            "Invalid global gradient; optimizer step was not applied",
            {"step": step, "cause": str(error)},
        ) from error
    state = getattr(net, "stability", {})
    stability_check(state, norm, step)
    net.stability = state
    opt.step()
    record = (
        inspector.after_step(norm, DESIGN["clip"]) if inspector is not None else None
    )
    if record is not None:
        record["distinct_pairs_in_update"] = len(set(addresses))
        record["loss_weights"] = net.loss_weights.detach().cpu().tolist()
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise TrainingInstability(
                "Nonfinite parameters after AdamW", {"step": step}
            )
    return total.cpu().tolist(), norm, record


def check_preflight_restore(net, opt, market, device, work):
    addr = market.training(1)[:1]
    x = batch(market, addr, False, device)["x"]
    anchor = torch.as_tensor(
        [market.get(addr[0], 512)["value"][0, 0]], dtype=torch.float64, device=device
    )
    original = witness(net.eval(), x, anchor)
    original_aux = auxiliary_witness(net, x)
    with tempfile.TemporaryDirectory(dir=work) as name:
        path = Path(name) / "trial.pt"
        start = time.monotonic()
        torch.save({"model": net.state_dict(), "optimizer": opt.state_dict()}, path)
        sha(path)
        disk_seconds = time.monotonic() - start
        disk_bytes = path.stat().st_size
        trial = torch.load(path, map_location="cpu", weights_only=True)
        restored, restored_opt = init(712, device, net.arm, net.loss_weights.tolist())
        restored.load_state_dict(trial["model"])
        restored_opt.load_state_dict(trial["optimizer"])
        if len(restored_opt.state) != sum(1 for _ in net.parameters()) or any(
            int(v["step"]) != 2 for v in restored_opt.state.values()
        ):
            raise ValueError("Preflight optimizer did not restore two updates")
        replay = witness(restored.eval(), x, anchor)
        for actual, expected in zip(replay, original):
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    actual_aux = auxiliary_witness(restored, x)
    for key, expected in original_aux.items():
        torch.testing.assert_close(actual_aux[key], expected, rtol=2e-6, atol=2e-6)
    return disk_seconds, disk_bytes


@torch.no_grad()
def training_monitor(net, market, device, folder, step):
    net.eval()
    rows = {}
    for period in DESIGN["periods"]:
        if ("train", period, 512) not in market.tables:
            continue
        addresses = market.draw(
            "train", period, 512, 8, np.random.default_rng([168, period])
        )
        actual = np.stack([market.get(a, 512)["value"][:, :4] for a in addresses])
        pred = reconstruct(net, market, addresses, actual[:, 0, 0], device)
        overall = metrics(
            np.stack([score(t, y) for t, y in zip(actual, pred)]).sum((0, 1))
        )
        with (
            atomic(folder / "fit" / f"{step}-{period}.npz") as tmp,
            tmp.open("wb") as stream,
        ):
            np.savez_compressed(
                stream, true=actual, prediction=pred, addresses=addresses
            )
        rows[str(period)] = {
            k: overall[k]
            for k in (
                "four_hit_rate",
                "price_mae_bp",
                "relative_return_mae_bp",
                "upper_mae_bp",
                "lower_mae_bp",
                "peak_recall",
                "valley_recall",
                "peak_precision",
                "valley_precision",
            )
        }
    save_json(folder / "fit" / f"{step}.json", rows)
    from .diagnostics import task_diagnostics

    task_diagnostics(net, market, device, folder, step)
    net.train()


def preflight(
    market, work, identity, device, arm="local", loss_weights=None, fixed_micro=None
):
    output = work / "preflight.json"
    name = torch.cuda.get_device_name(device)
    total = torch.cuda.get_device_properties(device).total_memory
    if output.is_file():
        record = json.loads(output.read_text())
        if (record["identity"], record["gpu"], record["total_bytes"]) == (
            identity,
            name,
            total,
        ):
            return record
        if (work / "plan.json").exists() or any(work.glob("seed-*/latest.json")):
            raise ValueError(
                "Existing run requires its recorded CUDA preflight identity and device profile"
            )
    trials = []
    for micro in [fixed_micro] if fixed_micro else DESIGN["micro_candidates"]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        net, opt = init(DESIGN["seeds"][0], device, arm, loss_weights)
        try:
            torch.cuda.synchronize(device)
            audit_start = time.monotonic()
            _, _, norms = update(net, opt, market, 1, micro, device, True)
            torch.cuda.synchronize(device)
            audit_seconds = time.monotonic() - audit_start
            update(net, opt, market, 2, micro, device)
            torch.cuda.synchronize(device)
            times = []
            for t in range(DESIGN["timed_updates"]):
                start = time.monotonic()
                update(net, opt, market, 3 + t, micro, device)
                torch.cuda.synchronize(device)
                times.append(time.monotonic() - start)
            trials.append(
                {
                    "micro_pairs": micro,
                    "latencies": times,
                    "p90_seconds": float(np.quantile(times, 0.9)),
                    "peak_reserved": torch.cuda.max_memory_reserved(device),
                    "peak_allocated": torch.cuda.max_memory_allocated(device),
                    "gradient_norms": norms,
                    "audited_update_seconds": audit_seconds,
                }
            )
            print(
                f"{arm} micro={micro}, full update p90 {trials[-1]['p90_seconds']:.2f}s, peak {trials[-1]['peak_reserved'] / 2**30:.1f} GiB",
                flush=True,
            )
        except torch.OutOfMemoryError:
            trials.append({"micro_pairs": micro, "oom": True})
            print(
                f"{arm} micro={micro}: CUDA OOM, retrying smaller chunks of the same 16-pair batch",
                flush=True,
            )
        finally:
            del net, opt
            gc.collect()
            torch.cuda.empty_cache()
    feasible = [x for x in trials if "p90_seconds" in x]
    if not feasible:
        raise RuntimeError("No full physical training update fits the visible GPU")
    best = min(feasible, key=lambda x: x["p90_seconds"])
    micro = best["micro_pairs"]
    net, opt = init(DESIGN["seeds"][0], device, arm, loss_weights)
    for step in (1, 2):
        update(net, opt, market, step, micro, device)
    opt.zero_grad(set_to_none=True)
    seconds, size = check_preflight_restore(net, opt, market, device, work)
    record = {
        "identity": identity,
        "gpu": name,
        "total_bytes": total,
        "parameters": sum(p.numel() for p in net.parameters()),
        "arm": arm,
        "loss_weights": net.loss_weights.detach().cpu().tolist(),
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "pyarrow": version("pyarrow"),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        **best,
        "candidates": trials,
        "checkpoint_write_hash_seconds": seconds,
        "checkpoint_bytes": size,
        "restored_two_step_optimizer_state_and_all_512_quotes": True,
    }
    save_json(output, record)
    del net, opt
    gc.collect()
    torch.cuda.empty_cache()
    return record


def read_checkpoint(folder, identity, seed):
    pointer = folder / "latest.json"
    if not pointer.exists():
        return None
    info = json.loads(pointer.read_text())
    path = folder / info["file"]
    if sha(path) != info["sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if (
        obj["identity"] != identity
        or obj["seed"] != seed
        or obj["step"] != info["step"]
    ):
        raise ValueError("Checkpoint belongs to a different run")
    return obj


def write_checkpoint(folder, net, opt, identity, seed, step, micro, exposure=None):
    free = shutil.disk_usage(folder).free
    if free < sum(p.numel() for p in net.parameters()) * 13 + 128 * (1 << 20):
        raise OSError(
            "Insufficient space for the next atomic checkpoint; latest completed checkpoint remains valid"
        )
    path = folder / f"step-{step}.pt"
    previous = folder / "latest.json"
    old = json.loads(previous.read_text())["file"] if previous.exists() else None
    with atomic(path) as tmp:
        torch.save(
            {
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "identity": identity,
                "seed": seed,
                "step": step,
                "micro": micro,
                "exposure_sha256": exposure,
                "stability": getattr(net, "stability", {}),
                "initial_parameter_sha256": getattr(
                    net, "initial_parameter_sha256", None
                ),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state(next(net.parameters()).device)
                    if next(net.parameters()).is_cuda
                    else None
                ),
            },
            tmp,
        )
    save_json(previous, {"file": path.name, "sha256": sha(path), "step": step})
    if old and old != path.name:
        (folder / old).unlink(missing_ok=True)


def train(market, work, identity, seed, micro, device, plan):
    target = training_steps(identity)
    folder = work / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "stability-stop.json").is_file():
        raise RuntimeError(
            "This run already stopped for instability; inspect its evidence instead of replaying the failed recipe"
        )
    net, opt = init(
        seed, device, identity.get("arm", "local"), identity.get("loss_weights")
    )
    from .balance import parameter_digest

    net.initial_parameter_sha256 = parameter_digest(net)
    paired = identity.get("paired_initializations")
    if paired is not None and paired[str(seed)] != net.initial_parameter_sha256:
        raise ValueError(
            "Formal initialization differs from the paired preflight fingerprint"
        )
    init_record = {
        "seed": seed,
        "arm": net.arm,
        "learned_parameter_sha256": net.initial_parameter_sha256,
    }
    init_path = folder / "initialization.json"
    if init_path.is_file() and json.loads(init_path.read_text()) != init_record:
        raise ValueError("Fresh initialization changed")
    if not init_path.exists():
        save_json(init_path, init_record)
    ck = read_checkpoint(folder, identity, seed)
    start = 0
    chain = "00" * 32
    expected = json.loads((ROOT / "configs/exposure.json").read_text())
    if ck:
        if ck["initial_parameter_sha256"] != net.initial_parameter_sha256:
            raise ValueError("Checkpoint initialization differs")
        net.stability = ck["stability"]
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        start = ck["step"]
        chain = ck["exposure_sha256"]
        if expected[str(start)] != chain:
            raise ValueError(
                "Restored sampling exposure differs from the frozen sequence"
            )
        if ck["micro"] != micro:
            raise ValueError(
                "Resume needs the preflight microbatch recorded by this run"
            )
        del ck
    print(f"{net.arm} seed {seed}: {start} -> {target}, micro={micro}", flush=True)
    if start == 0 or (
        start in DESIGN["fit_monitor_steps"]
        and not (folder / "fit" / f"{start}.json").is_file()
    ):
        training_monitor(net, market, device, folder, start)
    trace = folder / "traces" / f"from-{start}-{time.time_ns()}.jsonl"
    trace.parent.mkdir(exist_ok=True)
    recent = []
    for step in range(start + 1, target + 1):
        if (step - 1) % DESIGN["checkpoint_every"] == 0:
            check_next_block(plan, min(DESIGN["checkpoint_every"], target - step + 1))
        addresses = market.training(step)
        chain = exposure_digest(chain, addresses)
        try:
            terms, norm, audit = update(
                net,
                opt,
                market,
                step,
                micro,
                device,
                step % DESIGN["checkpoint_every"] == 0,
                addresses,
                target_steps=target,
            )
        except (TrainingInstability, FloatingPointError) as error:
            save_json(
                folder / "stability-stop.json",
                {
                    "step": step,
                    "identity": identity,
                    "reason": str(error),
                    "evidence": getattr(error, "evidence", {}),
                    "status": "failed_stability_no_promotion",
                    "previous_checkpoint_preserved": True,
                },
            )
            raise
        recent.append((terms, norm))
        if step == start + 1 or step % 32 == 0:
            mean_terms = np.mean([x[0] for x in recent], axis=0).tolist()
            norm_values = np.asarray([x[1] for x in recent])
            trace_row = {
                "step": step,
                "averaged_updates": len(recent),
                "unweighted_terms": mean_terms,
                "tasks": list(LABELS),
                "all_tasks_each_update": True,
                "weighted_loss": float(
                    np.dot(mean_terms, net.loss_weights.detach().cpu().numpy())
                ),
                "gradient_median": float(np.median(norm_values)),
                "gradient_p95": float(np.quantile(norm_values, 0.95)),
                "clip_fraction": float((norm_values > DESIGN["clip"]).mean()),
                "lr": opt.param_groups[0]["lr"],
            }
            with trace.open("a") as stream:
                stream.write(json.dumps(trace_row, allow_nan=False) + "\n")
            print(
                f"{net.arm} seed={seed} step={step}/{target} mean_reconstruction_delta_similarity_mask={[round(v, 4) for v in mean_terms]} grad_p50={trace_row['gradient_median']:.3g}",
                flush=True,
            )
            recent = []
        if step % DESIGN["checkpoint_every"] == 0 or step == target:
            if chain != expected[str(step)]:
                raise ValueError("Training exposure differs from frozen addresses")
            if step in DESIGN["fit_monitor_steps"]:
                training_monitor(net, market, device, folder, step)
            if audit:
                save_json(folder / "gradients" / f"{step}.json", audit)
            write_checkpoint(folder, net, opt, identity, seed, step, micro, chain)
    del opt, net
    gc.collect()
    torch.cuda.empty_cache()
