"""Paired zero-start training, gradient audits, compact atomic resume."""

import hashlib
import json
import math
import shutil
import time

import numpy as np
import torch

from .common import DESIGN as D
from .common import atomic, save_json, sha
from .data import exposure_digest
from .loss import batch, losses, parts
from .model import Network
from .prices import quotes


def create(arm, seed, device):
    torch.manual_seed(seed)
    net = Network(arm).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=D["lr"], weight_decay=0.01, foreach=False
    )
    return net, opt


def fingerprint(net):
    h = hashlib.sha256()
    shared = hashlib.sha256()
    for key, p in net.named_parameters():
        raw = p.detach().cpu().numpy().tobytes()
        h.update(key.encode() + raw)
        if not any(
            key.startswith(f"encoder.trunk.blocks.{i - 1}.ff.") for i in D["moe_layers"]
        ):
            shared.update(key.encode() + raw)
    return dict(
        all=h.hexdigest(),
        common=shared.hexdigest(),
        parameters=sum(p.numel() for p in net.parameters()),
    )


def steps_to_hash(sampler, count):
    digest = "00" * 32
    for step in range(1, count + 1):
        addr, meta = sampler.draw(step)
        digest = exposure_digest(digest, addr)
    return digest


def lr(step):
    phase = max(0.0, (step - D["warmup"]) / (D["updates"] - D["warmup"]))
    return (
        D["lr"]
        * min(1.0, step / D["warmup"])
        * (0.55 + 0.45 * math.cos(math.pi * phase))
    )


def probe_batch(sampler, step, device):
    addr, meta = sampler.draw(step)
    return batch(sampler.m, addr, step, device), meta, addr


@torch.no_grad()
def calibration(sampler, device):
    # Gather pair distances independently of the ranking temperature. Recompute
    # the initial mean of G at the resulting two fixed temperatures.
    torch.manual_seed(D["balance_seed"])
    net = Network("dense").to(device).eval()
    base = []
    pools = [[], []]
    for step in range(1, D["balance_steps"] + 1):
        data, meta, _ = probe_batch(sampler, step, device)
        total = torch.zeros(3, device=device)
        for subset, tris in parts(data, meta, 4):
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                vals, ds = losses(net, subset, tris, [1.0, 1.0])
            total += vals
            for k in range(2):
                pools[k].extend(ds[k])
        base.append(total)
        if step % 16 == 0:
            print("Train-only calibration", step, flush=True)
    means = torch.stack(base).mean(0)
    means[1] = 0
    temp = []
    for k, ds in enumerate(pools):
        d = torch.stack(ds)
        tau = d[d > 0].median()
        temp.append(float(tau))
        means[1] += (
            D["geometry"][k]
            * torch.nn.functional.softplus((d[:, 0] - d[:, 1]) / tau).mean()
        )
    if not all(math.isfinite(v) and v > 1e-8 for v in [*temp, *means.tolist()]):
        raise ValueError("Degenerate initialization scales")
    return {"temperature": temp, "scales": means.tolist()}


def update(net, opt, sampler, step, micro, cal, device, audit=False):
    net.train()
    opt.param_groups[0]["lr"] = lr(step)
    opt.zero_grad(set_to_none=True)
    total = torch.zeros(3, device=device)
    coeff = torch.tensor(D["outer"], device=device) / torch.tensor(
        cal["scales"], device=device
    )
    data, meta, addr = probe_batch(sampler, step, device)
    if audit:
        watched = list(net.encoder.trunk.parameters()) + [net.encoder.slots]
        old = [p.detach().clone() for p in watched]
        grads = [[torch.zeros_like(p) for p in watched] for _ in range(3)]
        for router in net.routers():
            router.observe = True
            router.trace.clear()
    for subset, tris in parts(data, meta, micro):
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            values, _ = losses(net, subset, tris, cal["temperature"])
            objective = coeff * values
        total += values.detach()
        if audit:
            for i in range(3):
                if i == 1 and not tris:
                    continue
                gs = torch.autograd.grad(
                    objective[i], watched, retain_graph=True, allow_unused=True
                )
                for dst, g in zip(grads[i], gs):
                    if g is not None:
                        dst.add_(g)
                del gs
        objective.sum().backward()
    norm = float(
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), D["clip"], error_if_nonfinite=True
        )
    )
    if norm > D["max_gradient_norm"] or not torch.isfinite(total).all():
        raise FloatingPointError(f"Unsafe gradient {norm} or loss at step {step}")
    log = {"loss": total.tolist(), "grad": norm, "lr": lr(step)}
    if audit:

        def dot(a, b):
            return torch.stack([(x * y).sum() for x, y in zip(a, b)]).sum()

        gram = torch.stack([torch.stack([dot(a, b) for b in grads]) for a in grads])
        if not torch.isfinite(gram).all() or (gram.diag() <= 0).any():
            raise RuntimeError("Missing shared task gradient")
        log["weighted_gram"] = gram.tolist()
        log["experts"] = []
        for router in net.routers():
            router.observe = False
            z = torch.cat([x.flatten() for x in router.trace])
            log["experts"].append(torch.bincount(z, minlength=4).tolist())
            router.trace.clear()
    opt.step()
    for router in net.routers():
        router.balance()
    if audit:
        delta = [p.detach() - x for p, x in zip(watched, old)]
        log["weighted_gradient_dot_update"] = [float(dot(g, delta)) for g in grads]
        net.eval()
        after = torch.zeros_like(total)
        with torch.no_grad():
            for subset, tris in parts(data, meta, micro):
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    after += losses(net, subset, tris, cal["temperature"])[0]
        if not torch.isfinite(after).all():
            raise FloatingPointError("Invalid post-update loss")
        log["after_same_batch"] = after.tolist()
        log["priorities"] = [r.priority.tolist() for r in net.routers()]
        net.train()
        if not torch.stack([torch.isfinite(p).all() for p in net.parameters()]).all():
            raise FloatingPointError("Non-finite weights")
    return log, addr


def save_training(path, value):
    with atomic(path) as tmp:
        torch.save(value, tmp)


def snapshot(folder, net, opt, identity, step, digest):
    if shutil.disk_usage(folder).free < 2 * 2**30:
        raise OSError("Keep 2 GiB free for checkpoint rotation")
    path = folder / f"step-{step}.pt"
    save_training(
        path,
        dict(
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            identity=identity,
            step=step,
            exposure=digest,
            rng=torch.random.get_rng_state(),
            gpu_rng=torch.cuda.get_rng_state()
            if next(net.parameters()).is_cuda
            else None,
        ),
    )
    record = dict(
        file=path.name, sha256=sha(path), step=step, identity=identity, exposure=digest
    )
    save_json(folder / "latest.json", record)
    # Only rotate this run's own previous steps, after atomically publishing the pointer.
    for old in folder.glob("step-*.pt"):
        if old.stem[5:].isdigit() and int(old.stem[5:]) < step:
            old.unlink()
    return record


def recover(folder, net, opt, identity, device):
    idx = json.loads((folder / "latest.json").read_text())
    path = folder / idx["file"]
    if (
        idx["file"] != f"step-{idx['step']}.pt"
        or idx["identity"] != identity
        or idx["sha256"] != sha(path)
    ):
        raise ValueError("Checkpoint receipt failed")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if (
        ck["step"] != idx["step"]
        or ck["identity"] != identity
        or ck["exposure"] != idx["exposure"]
        or not 0 < ck["step"] <= D["updates"]
    ):
        raise ValueError("Checkpoint metadata changed")
    net.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    if len(opt.state) != sum(1 for _ in net.parameters()) or any(
        int(v["step"]) != ck["step"] for v in opt.state.values()
    ):
        raise ValueError("Optimizer incomplete")
    torch.random.set_rng_state(ck["rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(ck["gpu_rng"], device)
    return idx


def train(folder, identity, plan, sampler, device, require_done=False):
    folder.mkdir(exist_ok=True, parents=True)
    net, opt = create(identity["arm"], identity["seed"], device)
    if fingerprint(net) != plan["initial"][folder.name]:
        raise ValueError("Initialization changed")
    start = 0
    digest = "00" * 32
    if (folder / "latest.json").exists():
        record = recover(folder, net, opt, identity, device)
        start = record["step"]
        digest = record["exposure"]
        if digest != steps_to_hash(sampler, start):
            raise ValueError("Resume exposure mismatch")
    if require_done and start != D["updates"]:
        raise RuntimeError("Incomplete run, use run to resume")
    print(
        folder.name,
        "restored",
        start,
        "target",
        D["updates"],
        "micro",
        plan["micro"],
        flush=True,
    )
    if start < D["updates"]:
        logpath = folder / "steps.jsonl"
        if logpath.exists():
            with atomic(logpath) as tmp:
                kept = []
                for line in logpath.read_text().splitlines()[:start]:
                    if json.loads(line)["step"] != len(kept) + 1:
                        raise ValueError("Nonconsecutive step history")
                    kept.append(line)
                if len(kept) != start:
                    raise ValueError("Step history missing")
                tmp.write_text("".join(line + "\n" for line in kept))
        elif start:
            raise ValueError("Missing log")
        tic = time.monotonic()
        with logpath.open("a", buffering=1) as f:
            for step in range(start + 1, D["updates"] + 1):
                result, addr = update(
                    net,
                    opt,
                    sampler,
                    step,
                    plan["micro"],
                    plan["calibration"],
                    device,
                    step % D["gradient_audit_every"] == 0,
                )
                digest = exposure_digest(digest, addr)
                f.write(
                    json.dumps(
                        dict(step=step, exposure=digest, **result), allow_nan=False
                    )
                    + "\n"
                )
                if step % 32 == 0 or step == start + 1:
                    print(
                        f"{folder.name} {step}/{D['updates']} S/G/R={np.round(result['loss'], 4).tolist()} grad={result['grad']:.3g} s/update={(time.monotonic() - tic) / (step - start):.3f}",
                        flush=True,
                    )
                if step % D["checkpoint_every"] == 0 or step == D["updates"]:
                    f.flush()
                    snapshot(folder, net, opt, identity, step, digest)
    return net.eval(), digest


@torch.no_grad()
def witness(net, b):
    with torch.autocast(
        b["x"].device.type, dtype=torch.bfloat16, enabled=b["x"].is_cuda
    ):
        z = net.encoder(b["x"], b["time"], b["period"])
        y = net.decoder(z)[0]
        q = net.questions(z, b["questions"], b["kind"])
        direct = net.direct(z)
    return [t.cpu() for t in [z, quotes(y, b["anchor"]), direct, *q]]


def witness_batch(sampler, device):
    rows, _ = sampler.draw(1)
    b = batch(sampler.m, rows[:1], 1, device)
    result = {k: v for k, v in b.items() if k not in ("truth", "direct", "path")}
    result["anchor"] = torch.tensor(
        sampler.m.get(rows[0], 513)["value"][:2, 0].copy(), device=device
    )
    return result
