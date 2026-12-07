"""CUDA-only training and a recoverable, content-bound checkpoint chain."""

import gc
import json
import math
import shutil
import time

import torch
from .common import DESIGN, ROOT, atomic, save_json, sha
from .data import batch, exposure_digest
from .loss import mixed_loss
from .model import Learner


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


def update(net, opt, market, step, micro, device, audit=False, addresses=None):
    if addresses is None:
        addresses = market.training(step)
    warm = DESIGN["warmup"]
    frac = max(0.0, (step - warm) / (DESIGN["updates"] - warm))
    lr = (
        DESIGN["lr"]
        * min(1.0, step / warm)
        * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    )
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    total = torch.zeros(8, device=device)
    norms = {} if audit else None
    for i in range(0, len(addresses), micro):
        chunk = addresses[i : i + micro]
        b = batch(market, chunk, True, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, terms = mixed_loss(net, b, norms if audit and i == 0 else None)
        frac_chunk = len(chunk) / len(addresses)
        (loss * frac_chunk).backward()
        total += terms * frac_chunk
    if audit:
        heads = {
            k: float(v.weight.grad.float().norm())
            for k, v in (
                ("encoder", net.encoder.final),
                ("history", net.fields),
                ("delta", net.delta),
                ("geometry", net.geometry),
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
    for micro in DESIGN["micro_candidates"]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        net, opt = init(DESIGN["seeds"][0], device)
        try:
            _, _, norms = update(net, opt, market, 1, micro, device, True)
            torch.cuda.synchronize(device)
            start = time.monotonic()
            update(net, opt, market, 2, micro, device)
            torch.cuda.synchronize(device)
            seconds = time.monotonic() - start
            record = {
                "identity": identity,
                "gpu": name,
                "total_bytes": total,
                "micro_pairs": micro,
                "seconds_per_update": seconds,
                "estimated_two_seed_update_hours": seconds
                * DESIGN["updates"]
                * len(DESIGN["seeds"])
                / 3600,
                "peak_reserved": torch.cuda.max_memory_reserved(device),
                "peak_allocated": torch.cuda.max_memory_allocated(device),
                "parameters": sum(p.numel() for p in net.parameters()),
                "gradient_norms": norms,
            }
            save_json(output, record)
            print("Full-update CUDA preflight", record, flush=True)
            return record
        except torch.OutOfMemoryError:
            print(
                f"OOM with {micro} pairs per microbatch; retaining all tasks and the same logical batch.",
                flush=True,
            )
        finally:
            del net, opt
            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError("One full paired window cannot fit on this GPU")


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


def train(market, work, identity, seed, micro, device):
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
    print(f"Seed {seed}: {start} -> {DESIGN['updates']}, micro={micro}", flush=True)
    for step in range(start + 1, DESIGN["updates"] + 1):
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
        )
        if step == 1 or step % 32 == 0:
            print(
                f"seed={seed} step={step}/{DESIGN['updates']} eight_terms={[round(v, 4) for v in terms]} grad={norm:.2f}",
                flush=True,
            )
        if step % DESIGN["checkpoint_every"] == 0 or step == DESIGN["updates"]:
            if chain != expected[str(step)]:
                raise ValueError("Training exposure differs from frozen addresses")
            write_checkpoint(folder, net, opt, identity, seed, step, micro, chain)
            if audit:
                save_json(folder / "gradients" / f"{step}.json", audit)
    del opt, net
    gc.collect()
    torch.cuda.empty_cache()
