"""Paired synthetic training and shared-encoder gradient audit."""

import copy
import hashlib
import math
import statistics
import time
import torch
from .signals import make, pack
from .net import IntervalNet, objective, update_teacher


def init(seed, device, cfg, rolling=False):
    torch.manual_seed(seed)
    net = IntervalNet()
    net.enc.configure(rolling)
    net.to(device)
    teacher = copy.deepcopy(net.enc).requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], weight_decay=0.01, foreach=False
    )
    return net, teacher, opt


def fingerprint(net, shared=False):
    h = hashlib.sha256()
    for name, v in net.state_dict().items():
        if shared and name in ("enc.channel", "enc.band"):
            continue
        h.update(name.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def flat(xs):
    return torch.cat([p.reshape(-1) for p in xs])


def total(parts, cfg):
    return sum(v * cfg["weights"][k] for k, v in parts.items())


def coefficient(terms, enc):
    # The norm ratio is treated as a scalar, never backpropagated.
    def norm(k):
        gradients = torch.autograd.grad(
            terms[k], tuple(enc.parameters()), retain_graph=True
        )
        return flat(gradients).norm()

    nr, nt = norm("net"), norm("travel")
    if not torch.isfinite(nr + nt) or min(nr.item(), nt.item()) <= 0:
        raise ArithmeticError("No usable reference norm")
    return 0.5 * (nr / nt).clamp(0.01, 1).item()


def train_one(net, teacher, opt, data, flags, cfg, audit, adjust=False):
    opt.zero_grad(set_to_none=True)
    terms = objective(net, teacher, data, *flags)
    if adjust:
        cfg["weights"]["travel"] = coefficient(terms, net.enc)
    loss = total(terms, cfg)
    if audit:
        params = list(net.enc.parameters())
        old = flat(params).detach().clone()
        grads = []
        absent = {}
        for k, v in terms.items():
            gs = torch.autograd.grad(
                v * cfg["weights"][k], params, retain_graph=True, allow_unused=True
            )
            # EMA teacher is detached. Alignment and placement never use the online short projection.
            absent[k] = [
                name
                for (name, _), g in zip(net.enc.named_parameters(), gs, strict=True)
                if g is None
            ]
            expected = (
                ["squeeze.64.weight", "squeeze.64.bias"]
                if k in ("align", "position")
                else []
            )
            if absent[k] != expected:
                raise ArithmeticError((k, absent[k]))
            grads.append(
                flat(
                    [
                        torch.zeros_like(p) if g is None else g
                        for p, g in zip(params, gs, strict=True)
                    ]
                )
            )
        G = torch.stack(grads)
    loss.backward()
    if audit:
        residual = (flat([p.grad for p in params]) - G.sum(0)).norm() / G.sum(
            0
        ).norm().clamp_min(1e-8)
        if not torch.isfinite(G).all().item() or residual.item() > 2e-4:
            raise ArithmeticError("Gradient sum failure")
    unclipped = torch.nn.utils.clip_grad_norm_(
        net.parameters(), cfg["clip"], error_if_nonfinite=True, foreach=False
    )
    opt.step()
    row = None
    if audit:
        with torch.no_grad():
            # Same input, same teacher, actual shared-encoder step. Report whole-network loss too.
            delta = flat(params) - old
            new = objective(net, teacher, data, *flags)
            gram = G @ G.T
            norms = G.norm(dim=1)
            cos = gram / (norms[:, None] * norms[None, :]).clamp_min(1e-16)
            row = dict(
                absent=absent,
                travel_weight=cfg["weights"]["travel"],
                before={k: v.item() for k, v in terms.items()},
                after={k: v.item() for k, v in new.items()},
                norm=norms.tolist(),
                cos=cos.tolist(),
                dot_update=(G @ delta).tolist(),
                aggregate_ratio=(G.sum(0).norm() / norms.sum().clamp_min(1e-8)).item(),
                gradient_residual=residual.item(),
                raw_clip_norm=unclipped.item(),
                total=loss.item(),
                total_after=total(new, cfg).item(),
            )
    update_teacher(teacher, net.enc, cfg["ema"])
    return loss.detach(), row


def benchmark(cfg, rolling):
    """Separate inputs, fresh objects, joint objective only. Never choose on evaluation accuracy."""
    torch.set_num_threads(2)
    data = make(8039, 1, cfg["batch"])
    result = {}
    for device in ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]:
        try:
            net, teacher, opt = init(913, device, cfg, rolling)
            first = None
            times = []
            for j in range(15):
                if device == "mps":
                    torch.mps.synchronize()
                now = time.perf_counter()
                b = pack(*(v.to(device) for v in data))
                loss, row = train_one(net, teacher, opt, b, (1, 1), cfg, j == 0)
                if device == "mps":
                    torch.mps.synchronize()
                if j == 0:
                    first = (
                        flat([p.grad for p in net.parameters()]).detach().cpu().clone()
                    )
                    losses = torch.tensor(list(row["before"].values()))
                    if device == "cpu":
                        ref = first
                        vals = losses
                    gap = float((first - ref).norm() / ref.norm())
                    diff = float((losses - vals).abs().max())
                if j >= 5:
                    times.append(1000 * (time.perf_counter() - now))
            result[device] = dict(
                ms=statistics.median(times),
                max_loss_diff=diff,
                relative_gradient_diff=gap,
            )
        except Exception as err:
            if device == "cpu":
                raise
            result["mps"] = {"error": str(err)}
    a = result.get("mps", {})
    result["chosen"] = (
        "mps"
        if a.get("ms", math.inf) < result["cpu"]["ms"]
        and a["max_loss_diff"] < 1e-4
        and a["relative_gradient_diff"] < 1e-3
        else "cpu"
    )
    return result


def check_speed(cfg):
    both = [benchmark(cfg, rolling) for rolling in ("static", "both")]
    valid = all(
        a.get("mps", {}).get("max_loss_diff", 1) < 1e-4
        and a.get("mps", {}).get("relative_gradient_diff", 1) < 1e-3
        for a in both
    )
    choose_mps = valid and sum(a["mps"]["ms"] for a in both) < sum(
        a["cpu"]["ms"] for a in both
    )
    return {
        "static": both[0],
        "both": both[1],
        "single_step_choice": "mps" if choose_mps else "cpu",
        "chosen": "cpu",
        "reason": "match predecessor; four independent processes",
    }


def train(seed, arm, cfg, device):
    cfg = copy.deepcopy(cfg)
    net, teacher, opt = init(seed, device, cfg, arm.split("_")[0])
    initial = fingerprint(net, True)
    entire_initial = fingerprint(net)
    exposure = hashlib.sha256()
    audits = []
    weights = []
    losses = []
    for step in range(1, cfg["steps"] + 1):
        x, addr = make(cfg["train_stream"], step, cfg["batch"])
        exposure.update(x.numpy().tobytes())
        exposure.update(addr.numpy().tobytes())
        batch = pack(x.to(device), addr.to(device))
        loss, row = train_one(
            net,
            teacher,
            opt,
            batch,
            cfg["arms"][arm],
            cfg,
            step % cfg["audit_every"] == 0,
            adjust=arm.endswith("_balanced") and (step - 1) % cfg["interval"] == 0,
        )
        weights.append(cfg["weights"]["travel"])
        losses.append(float(loss.item()))
        if not math.isfinite(losses[-1]):
            raise ArithmeticError("Invalid loss")
        if row is not None:
            audits.append(dict(step=step, **row))
        if step % 256 == 0:
            print(seed, arm, step, flush=True)
    record = dict(
        seed=seed,
        arm=arm,
        initial=initial,
        entire_initial=entire_initial,
        final=fingerprint(net),
        exposure=exposure.hexdigest(),
        audit=audits,
        trace=losses,
        travel_weights=weights,
    )
    state = dict(
        seed=seed,
        arm=arm,
        step=cfg["steps"],
        model=net.state_dict(),
        teacher=teacher.state_dict(),
        optimizer=opt.state_dict(),
    )
    return net, record, state
