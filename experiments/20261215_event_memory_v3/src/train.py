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
from .loss import losses, windows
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
    common = hashlib.sha256()

    for key, p in net.named_parameters():
        raw = p.detach().cpu().numpy().tobytes()
        h.update(key.encode() + raw)
        if not key.startswith("events."):
            common.update(key.encode() + raw)
    return dict(
        all=h.hexdigest(),
        common=common.hexdigest(),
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


@torch.no_grad()
def monitor(net, sampler, device):
    """A fixed training-partition panel. No optimizer step, selection, or exposure change."""
    from .score import metrics, score

    addresses, sizes = sampler.draw(D["updates"] + 500)
    x, anchor = windows(sampler.m, addresses, device)
    z = torch.cat([feed(net, u, device) for u in x.split(8)])
    loss = losses(net, z, x, sizes)

    # Monitor only window A, so overlapping view B does not double the physical counts.
    def summarize(source, single):
        y = quotes(net.decoder(source, root_only=single)[0], anchor[:16]).cpu().numpy()
        if not torch.isfinite(loss).all() or not np.isfinite(y).all() or np.any(y <= 0):
            raise FloatingPointError("Nonfinite training monitor")
        result = {}
        for period, group, part in zip(
            D["periods"],
            np.split(np.array(addresses), np.cumsum(sizes)[:-1]),
            np.split(y, np.cumsum(sizes)[:-1]),
            strict=True,
        ):
            metrics_physical = metrics(
                np.stack(
                    [
                        score(sampler.m.get(tuple(a), 513)["value"][:512, :4], pred)
                        for a, pred in zip(group, part, strict=True)
                    ]
                ).sum((0, 1))
            )
            result[str(period)] = {
                k: metrics_physical[k]
                for k in (
                    "price_mae_bp",
                    "four_hit_rate",
                    "peak_recall",
                    "valley_recall",
                    "peak_precision",
                    "valley_precision",
                    "flat_false_rate",
                    "trend_false_rate",
                )
            }
        return result

    out = dict(
        loss=loss.tolist(),
        by_period=summarize(z[:16], False),
        single_by_period=summarize(z[:16, -1], True),
        addresses=addresses,
    )
    if net.encoder.arm == "event":
        from .events import event_terms

        out["event_terms"] = event_terms(net.events, z, x, sizes).tolist()
    return out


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
                if step == 1 or step % D["monitor_every"] == 0:
                    result["fixed_train"] = monitor(net, sampler, device)
                    print(
                        folder.name,
                        "fixed TRAIN monitor",
                        step,
                        "single",
                        result["fixed_train"]["single_by_period"]["1"],
                        "full",
                        result["fixed_train"]["by_period"]["1"],
                        flush=True,
                    )
                f.write(
                    json.dumps(
                        dict(step=step, exposure=digest, **result), allow_nan=False
                    )
                    + "\n"
                )
                if step % 32 == 0 or step == start + 1:
                    print(
                        f"{folder.name} {step}/{D['updates']} structure/middle/price={np.round(result['loss'], 4).tolist()} single/full price={np.round(result['price_single_full'], 4).tolist()} grad={result['grad']:.3g} s/update={(time.monotonic() - tic) / (step - start):.3f}",
                        flush=True,
                    )
                if step % D["checkpoint_every"] == 0 or step == D["updates"]:
                    f.flush()
                    snapshot(folder, net, opt, identity, step, digest)
    return net.eval(), digest


def feed(net, x, device):
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        return net.encoder(x)


def calibration(sampler, device):
    """Measure the unweighted gradients on the same shared trunk, never update it."""
    norms = []
    means = []
    for arm in D["arms"]:
        net, opt = create(arm, D["balance_seed"], device)
        for step in range(1, D["balance_steps"] + 1):
            log, _ = update(net, opt, sampler, step, 4, None, device, audit=True)
            norms.append(torch.tensor(log["weighted_gram"]).diag().sqrt())
            means.append(torch.tensor(log["loss"]))
        del net, opt
    measurements = torch.stack(norms).reshape(2, D["balance_steps"], 3)
    # Common S and R normalization, separate middle scales for different units.
    med = measurements.flatten(0, 1).median(0).values
    middle = measurements[:, :, 1].median(1).values
    if not torch.isfinite(middle).all() or (middle <= 1.0e-8).any():
        raise RuntimeError("Disconnected middle task")
    if not torch.isfinite(med).all() or (med <= 1e-8).any():
        raise RuntimeError("A task is disconnected at calibration")
    reference = med.log().mean().exp()
    raw = med / reference
    # Protect against an extreme multiplier if one norm is initially very small.
    scale = raw.clamp(0.125, 8.0)
    return dict(
        scales=scale.tolist(),
        median_norms=med.tolist(),
        initial_by_arm=torch.stack(means).reshape(2, -1, 3).mean(1).tolist(),
        middle_scales={
            k: float(v)
            for k, v in zip(
                D["arms"], (middle / reference).clamp(0.125, 8.0), strict=True
            )
        },
        middle_norms=middle.tolist(),
    )


def update(net, opt, sampler, step, micro, cal, device, audit=False):
    net.train()
    opt.param_groups[0]["lr"] = lr(step)
    opt.zero_grad(set_to_none=True)
    addr, sizes = sampler.draw(step)
    x, _ = windows(sampler.m, addr, device)
    if micro not in (4, 8, 16) or len(x) != 32:
        raise ValueError("Logical batch must stay fixed")
    coeff = (
        torch.ones(3, device=device)
        if cal is None
        else torch.tensor(D["outer"], device=device)
        / torch.tensor(cal["scales"], device=device)
    )
    if cal is not None and "middle_scales" in cal:
        coeff[1] = D["outer"][1] / cal["middle_scales"][net.encoder.arm]
    chunks = x.split(2 * micro)
    if len(chunks) > 1:
        # Use exactly the training operation and dtype for both passes. No dropout, BN or routing state.
        z = torch.cat([feed(net, u, device).detach() for u in chunks])
        z.requires_grad_()
    else:
        net.encoder.inspect = audit
        z = feed(net, x, device)
    loss, pair = losses(net, z, x, sizes, return_prices=True)
    price_log = {}
    if audit:
        # Probe the two unscaled prices before mixing. Never accumulate into optimizer grads.
        single, full = (
            torch.autograd.grad(t, z, retain_graph=True)[0].detach() for t in pair
        )
        if (
            torch.count_nonzero(single[:, :-1])
            or not torch.isfinite(single).all()
            or not torch.isfinite(full).all()
        ):
            raise RuntimeError("Invalid isolated price path")
        norms = [float(g.norm()) for g in (single[:, -1], full[:, -1], full[:, :-1])]
        if min(norms) <= 0:
            raise RuntimeError("Disconnected price path")
        price_log = dict(
            single_root=norms[0],
            full_root=norms[1],
            full_local=norms[2],
            cosine_on_root=float(
                (single[:, -1] * full[:, -1]).sum() / (norms[0] * norms[1])
            ),
        )
    objective = coeff * loss
    if audit:
        watched = list(net.encoder.trunk.parameters())
        old = [v.detach().clone() for v in watched]
        grads = [[torch.zeros_like(v) for v in watched] for _ in range(3)]
        dz = [
            torch.autograd.grad(t, z, retain_graph=True)[0].detach() for t in objective
        ]
        coverage = []

        def inspect(part, index):
            for j in range(3):
                g = torch.autograd.grad(
                    part, watched, dz[j].split(2 * micro)[index], retain_graph=True
                )
                for buf, v in zip(grads[j], g, strict=True):
                    buf.add_(v)
            # retain_grad also records autograd.grad calls: reset before the actual update.
            for rec in net.encoder.records:
                rec.grad = None

        def collect():
            coverage.append(
                torch.stack(
                    [
                        (v.grad.abs().sum((-1, -2)) > 0).float().mean()
                        for v in net.encoder.records
                    ]
                )
            )
            net.encoder.records.clear()

    if len(chunks) == 1 and audit:
        inspect(z, 0)
    objective.sum().backward()
    if len(chunks) == 1 and audit:
        collect()
    if len(chunks) > 1:
        net.encoder.inspect = audit
        for index, (u, orig, grad) in enumerate(
            zip(
                chunks,
                z.detach().split(2 * micro),
                z.grad.split(2 * micro),
                strict=True,
            )
        ):
            part = feed(net, u, device)
            if audit:
                torch.testing.assert_close(orig, part.detach(), rtol=0, atol=0)
                inspect(part, index)
            part.backward(grad)
            if audit:
                collect()
    net.encoder.inspect = False
    norm = float(
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), D["clip"], error_if_nonfinite=True
        )
    )
    if norm > D["max_gradient_norm"] or not torch.isfinite(loss).all():
        raise FloatingPointError(f"Unsafe update {step}, gradient {norm}")
    log = dict(
        loss=loss.detach().tolist(),
        grad=norm,
        lr=lr(step),
        price_single_full=torch.stack(pair).detach().tolist(),
    )
    if audit:

        def dot(a, b):
            return torch.stack([(x * y).sum() for x, y in zip(a, b, strict=True)]).sum()

        gram = torch.stack([torch.stack([dot(a, b) for b in grads]) for a in grads])
        if not torch.isfinite(gram).all() or (gram.diag() <= 0).any():
            raise RuntimeError("Broken gradient path")
        log.update(
            price_gradients=price_log,
            weighted_gram=gram.tolist(),
            score_gradient_coverage=torch.stack(coverage).mean(0).tolist(),
            embedding_gradient_norms=[float(g.norm()) for g in dz],
        )
        if any(p.grad is None for p in net.parameters()):
            raise RuntimeError("Disconnected parameter")
        if not all(v > 0 for v in log["score_gradient_coverage"]):
            raise RuntimeError("Disconnected score")
    if cal is None:
        return log, addr
    opt.step()
    if audit:
        delta = [v.detach() - a for v, a in zip(watched, old, strict=True)]
        log["weighted_gradient_dot_update"] = [float(dot(g, delta)) for g in grads]
        with torch.no_grad():
            after = losses(
                net, torch.cat([feed(net, u, device) for u in chunks]), x, sizes
            )
        if not torch.isfinite(after).all():
            raise FloatingPointError("Nonfinite post-update loss")
        log["after_same_batch"] = after.tolist()
    return log, addr


@torch.no_grad()
def witness(net, b):
    z = feed(net, b["x"], b["x"].device)
    y = net.decoder(z)[0]
    single = net.decoder(z[:, -1], root_only=True)[0]
    return [
        t.cpu()
        for t in [
            z,
            quotes(y, b["anchor"]),
            *net.direct(z),
            quotes(single, b["anchor"]),
        ]
    ]


def witness_batch(sampler, device):
    rows, _ = sampler.draw(1)
    x, anchor = windows(sampler.m, rows[:1], device)
    return dict(x=x, anchor=anchor)
