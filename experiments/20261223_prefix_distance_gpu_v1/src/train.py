"""Full triangular price supervision. Chunking changes no prefix weight."""

import math
import os

import numpy as np
import torch
from torch.nn import functional as F

from .data import raw
from .identity import CFG, atomic, check, digest, read, save, stamp
from .net import Model, components, factors


def architecture():
    return {k: CFG[k] for k in ("n", "width", "dimension")}


def start(seed, device, arch=None):
    torch.manual_seed(seed)
    net = Model(**(architecture() if arch is None else arch)).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=CFG["lr"], weight_decay=0.0, foreach=False
    )
    return net, opt


def lr(step, total):
    warm = min(CFG["warmup"], total // 4)
    if step <= warm:
        return CFG["lr"] * step / warm
    t = (step - warm) / (total - warm)
    return CFG["floor"] + (CFG["lr"] - CFG["floor"]) * (1 + math.cos(math.pi * t)) / 2


def batch(bars, train, order, step, device):
    return torch.tensor(
        raw(bars, [train[k] for k in order[step - 1]]),
        device=device,
        dtype=torch.float64,
    )


def gradients(net, p, unit, chunk, beta, audit=False, arm="original"):
    net.zero_grad(set_to_none=True)
    x, q, a = factors(p, unit)
    params = list(net.parameters())
    if (
        params[0].dtype == torch.float64
    ):  # Independent high-precision synthetic equivalence check only.
        x, q = x.double(), q.double()
    assert x.size(1) == net.n
    losses = x.new_zeros(2)
    if audit:
        gp = [torch.zeros_like(v) for v in params]
        gn = [torch.zeros_like(v) for v in params]
        rows = []
        age_stats = x.new_zeros((net.n, 4))
        true_probs = []
    for lo in range(0, net.n, chunk):
        end = min(net.n, lo + chunk)
        z = net.encoder(x[:, :end], a, lo)
        result = net.decoder(z.flatten(0, 1), backup=True)
        P, L = components(result, z, q, a, lo, net.n, unit, arm)
        losses += torch.stack((P.detach(), L.detach()))
        if audit:
            partial = torch.autograd.grad(
                P,
                params + [z, result[2], result[3]],
                retain_graph=True,
                allow_unused=True,
            )
            lengths = torch.autograd.grad(
                L, params, retain_graph=True, allow_unused=True
            )
            for target, terms in ((gp, partial[:-3]), (gn, lengths)):
                for v, g in zip(target, terms):
                    if g is not None:
                        v.add_(g)
            rows.append(partial[-3].norm(dim=2).sum(0))
            with torch.no_grad():
                labels = torch.arange(lo, end, device=x.device).repeat(len(x))
                keep = torch.arange(net.n, device=x.device)[None, :] <= labels[:, None]
                age_stats[:, 0] += keep.sum(0)
                age_stats[:, 1] += (keep & result[1]).sum(0)
                for j, v in enumerate(partial[-2:], 2):
                    age_stats[:, j] += v.abs().sum((0, 2))
                true_probs.append(
                    result[0]
                    .softmax(1)
                    .gather(1, labels[:, None])
                    .reshape(len(x), -1)
                    .mean(0)
                )
            del partial, lengths
        (P + beta * L).backward()
        del result, z, P, L
    if not torch.isfinite(losses).all():
        raise ArithmeticError("Nonfinite objective")
    info = None
    if audit:
        merge = torch.cat

        def flat(vals):
            return merge([u.flatten() for u in vals])

        g = flat([p.grad for p in params])
        split = flat(gp) + beta * flat(gn)
        diff = (g - split).norm() / split.norm().clamp_min(1e-20)
        rows = torch.cat(rows)
        if not (diff < 0.002 and torch.isfinite(rows).all() and (rows > 0).all()):
            raise ArithmeticError(
                f"gradient split or missing prefix {diff.item()} {rows.min().item()}"
            )
        info = {
            "relative_error": float(diff),
            "row_min": float(rows.min()),
            "row_max": float(rows.max()),
            "rows": len(rows),
        }
        info["truth_probability_by_length"] = torch.cat(true_probs).tolist()
        info["age_total_present_hard_backup_output_grad_l1"] = age_stats.tolist()
        # Absolute gradients at output prices, not shares of parameter updates.
        info["distance_gradients"] = {}
        for label, sl in (
            ("near64", slice(0, net.n // 8)),
            ("old64", slice(net.n - net.n // 8, net.n)),
            ("old16", slice(net.n - max(1, net.n // 32), net.n)),
        ):
            cut = age_stats[sl].sum(0)
            info["distance_gradients"][label] = dict(
                visible=float(cut[1] / cut[0].clamp_min(1)),
                hard=float(cut[2]),
                backup=float(cut[3]),
                fraction=float(cut[2:].sum() / age_stats[:, 2:].sum().clamp_min(1e-25)),
            )
        named = list(net.named_parameters())
        for name, patterns in (
            ("encoder", ("encoder.",)),
            ("decoder", ("decoder.",)),
            ("rotation", ("encoder.freq", "decoder.freq")),
            ("path", ("encoder.path.",)),
            ("length", ("decoder.summary.",)),
        ):
            ix = [i for i, (k, p) in enumerate(named) if k.startswith(patterns)]
            u, v = [flat([t[i] for i in ix]) for t in (gp, gn)]
            info[name] = [
                float(u.norm()),
                float(v.norm()),
                float(F.cosine_similarity(u, v, dim=0)),
            ]
        info["_vectors"] = (flat(gp), flat(gn), flat([p.detach() for p in params]))
    return losses.tolist(), info


def advance(net, opt, p, unit, chunk, beta, step, total, audit=False, arm="original"):
    net.train()
    losses, info = gradients(net, p, unit, chunk, beta, audit, arm)
    eta = lr(step, total)
    opt.param_groups[0]["lr"] = eta
    norm = float(
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), CFG["clip"], error_if_nonfinite=True
        )
    )
    opt.step()
    if audit:
        u, v, origin = info.pop("_vectors")
        d = torch.nn.utils.parameters_to_vector(net.parameters()).detach() - origin
        info["price_length_weighted_joint_dot_step"] = [
            float(u @ d),
            float(beta * (v @ d)),
            float((u + beta * v) @ d),
        ]
        info["step_norm"] = float(d.norm())
        if not torch.isfinite(d).all() or not d.norm() > 0:
            raise ArithmeticError("optimizer did not advance")
    return dict(
        step=step, price=losses[0], length=losses[1], grad=norm, lr=eta, audit=info
    )


def persist(folder, net, opt, step, plan, seed, history, arch=None, milestone=False):
    p = folder / f"step-{step}.pt"
    device = next(net.parameters()).device
    state = dict(
        model=net.state_dict(),
        optimizer=opt.state_dict(),
        architecture=arch or architecture(),
        unit=plan["unit"],
        step=step,
        identity=digest(plan),
        seed=seed,
        history=history,
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )
    with atomic(p) as tmp:
        with tmp.open("wb") as f:
            torch.save(state, f)
    receipt = dict(name=p.name, step=step, seed=seed, identity=digest(plan), **stamp(p))
    # Publish links and their stamps before advancing latest. A retry may follow a crash.
    if milestone and step < plan["steps"]:
        alias = folder / f"snapshot-{step}.pt"
        alias.unlink(missing_ok=True)
        os.link(p, alias)
        save(
            folder / f"snapshot-{step}.json",
            dict(**stamp(alias), step=step, identity=digest(plan), seed=seed),
        )
    save(folder / "latest.json", receipt)
    # Only retire older numbered training steps. Milestones have separate hard links.
    for f in folder.glob("step-*.pt"):
        if not f.stem[5:].isdigit():
            continue
        old = int(f.stem[5:])
        if old < step - CFG["checkpoint_every"] and old % CFG["checkpoint_every"] == 0:
            f.unlink()
    return p


def resume(folder, plan, seed, device, arch=None):
    net, opt = start(seed, device, arch)
    r = read(folder / "latest.json")
    if not (
        r["seed"] == seed
        and 0 < r["step"] <= plan["steps"]
        and r["identity"] == digest(plan)
        and r["name"] == f"step-{r['step']}.pt"
    ):
        raise ValueError("checkpoint receipt")
    p = folder / r["name"]
    check(p, r)
    state = torch.load(p, map_location="cpu", weights_only=True)
    if (
        state["seed"],
        state["identity"],
        state["step"],
        state["unit"],
        state["architecture"],
    ) != (seed, digest(plan), r["step"], plan["unit"], arch or architecture()):
        raise ValueError("wrong model")
    net.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    return net, opt, r["step"], state["history"]


def calibration(bars, train, orders, unit, device, chunk):
    pair = []
    records = []
    for seed in CFG["seeds"]:
        net, _ = start(seed, device)
        for step in (1, 2, 3):
            x = batch(bars, train, orders[seed], step, device)
            for arm in CFG["arms"]:
                _, a = gradients(net, x, unit, chunk, 1.0, True, arm)
                a.pop("_vectors")
                pair.append(a["encoder"])
                records.append(
                    dict(
                        seed=seed,
                        step=step,
                        arm=arm,
                        encoder=a["encoder"],
                        distance=a["distance_gradients"],
                    )
                )
    p, n, cos = np.median(pair, axis=0)
    beta = float(p / n) if n > 1e-10 else 0.0
    if not (
        np.isfinite(pair).all()
        and min(p, n) > 1e-10
        and 1e-5 < beta < 1e4
        and cos > -0.98
    ):
        raise ArithmeticError(f"Gradient calibration failed: {pair}")
    return beta, records
