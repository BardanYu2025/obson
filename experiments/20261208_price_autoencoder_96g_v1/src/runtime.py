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
from .loss import mixed_loss
from .model import Learner
from .inference import reconstruct
from .package import witness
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


def init(seed, device):
    torch.manual_seed(seed)
    net = Learner().to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=DESIGN["lr"], betas=(0.9, 0.95), weight_decay=0.05
    )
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
    total = torch.zeros(3, device=device)
    norms = {} if audit else None
    for i in range(0, len(addresses), micro):
        chunk = addresses[i : i + micro]
        b = batch(market, chunk, True, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            loss, terms = mixed_loss(net, b, norms if audit and i == 0 else None)
        frac_chunk = len(chunk) / len(addresses)
        (loss * frac_chunk).backward()
        total += terms * frac_chunk
    if audit:
        heads = {
            k: float(v.weight.grad.float().norm())
            for k, v in (
                ("encoder", net.encoder.final),
                ("address_read", net.expand),
                ("decoder_last", net.decoder[-1].down),
                ("prices", net.output),
            )
        }
        if not all(math.isfinite(v) for v in heads.values()):
            raise ValueError(f"Nonfinite training gradient: {heads}")
        if step == 1 and not all(v > 0 for v in heads.values()):
            raise ValueError(f"Missing preflight gradient: {heads}")
        norms["module_norms"] = heads
        norms["distinct_pairs_in_update"] = len(set(addresses))
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), DESIGN["clip"], error_if_nonfinite=True
    )
    opt.step()
    return total.cpu().tolist(), float(norm), norms


def check_preflight_restore(net, opt, market, device, work):
    addr = market.training(1)[:1]
    x = batch(market, addr, False, device)["x"]
    anchor = torch.as_tensor(
        [market.get(addr[0], 512)["value"][0, 0]], dtype=torch.float64, device=device
    )
    original = witness(net.eval(), x, anchor)
    with tempfile.TemporaryDirectory(dir=work) as name:
        path = Path(name) / "trial.pt"
        start = time.monotonic()
        torch.save({"model": net.state_dict(), "optimizer": opt.state_dict()}, path)
        sha(path)
        disk_seconds = time.monotonic() - start
        disk_bytes = path.stat().st_size
        trial = torch.load(path, map_location="cpu", weights_only=True)
        restored, restored_opt = init(712, device)
        restored.load_state_dict(trial["model"])
        restored_opt.load_state_dict(trial["optimizer"])
        if len(restored_opt.state) != sum(1 for _ in net.parameters()) or any(
            int(v["step"]) != 2 for v in restored_opt.state.values()
        ):
            raise ValueError("Preflight optimizer did not restore two updates")
        replay = witness(restored.eval(), x, anchor)
        for actual, expected in zip(replay, original):
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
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
    net.train()


def preflight(market, work, identity, device):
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
    for micro in DESIGN["micro_candidates"]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        net, opt = init(DESIGN["seeds"][0], device)
        try:
            _, _, norms = update(net, opt, market, 1, micro, device, True)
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
                }
            )
            print(
                f"micro={micro}, full update p90 {trials[-1]['p90_seconds']:.2f}s, peak {trials[-1]['peak_reserved'] / 2**30:.1f} GiB",
                flush=True,
            )
        except torch.OutOfMemoryError:
            trials.append({"micro_pairs": micro, "oom": True})
            print(
                f"micro={micro}: CUDA OOM, retrying smaller chunks of the same 16-pair batch",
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
    net, opt = init(DESIGN["seeds"][0], device)
    for step in (1, 2):
        update(net, opt, market, step, micro, device)
    opt.zero_grad(set_to_none=True)
    seconds, size = check_preflight_restore(net, opt, market, device, work)
    record = {
        "identity": identity,
        "gpu": name,
        "total_bytes": total,
        "parameters": sum(p.numel() for p in net.parameters()),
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
    net, opt = init(seed, device)
    ck = read_checkpoint(folder, identity, seed)
    start = 0
    chain = "00" * 32
    expected = json.loads((ROOT / "configs/exposure.json").read_text())
    if ck:
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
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
    print(f"Seed {seed}: {start} -> {target}, micro={micro}", flush=True)
    if start == 0 or (
        start in DESIGN["fit_monitor_steps"]
        and not (folder / "fit" / f"{start}.json").is_file()
    ):
        training_monitor(net, market, device, folder, start)
    for step in range(start + 1, target + 1):
        if (step - 1) % DESIGN["checkpoint_every"] == 0:
            check_next_block(plan, min(DESIGN["checkpoint_every"], target - step + 1))
        addresses = market.training(step)
        chain = exposure_digest(chain, addresses)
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
        if step == 1 or step % 32 == 0:
            print(
                f"seed={seed} step={step}/{target} path_shape_edges={[round(v, 4) for v in terms]} grad={norm:.2f}",
                flush=True,
            )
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
