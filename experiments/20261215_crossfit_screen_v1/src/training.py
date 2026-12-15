"""Only synthetic parents. No weight or dataset argument."""

import hashlib
import math
import torch
from torch.nn import functional as F
from .candles import C, batch, inputs
from .model import read, store, Codec


def generator(seed):
    return torch.Generator().manual_seed(seed)


def model(seed):
    torch.manual_seed(seed)
    return Codec()


def update_hash(digest, fields):
    for k, x in sorted(fields.items()):
        digest.update(k.encode())
        if torch.is_tensor(x):
            digest.update(str(x.shape).encode())
            digest.update(x.detach().numpy().tobytes())
        else:
            digest.update(str(x).encode())


def checksum(fields):
    digest = hashlib.sha256()
    update_hash(digest, fields)
    return digest.hexdigest()


def shape(x):
    o, h, low, c = x.unbind(-1)
    return (
        o[:, 1:] - c[:, :-1],
        c - o,
        h - torch.maximum(o, c),
        torch.minimum(o, c) - low,
    )


def scales():
    g = generator(C["calibration_seed"])
    batches = [batch(g, i) for i in range(C["calibration_batches"])]

    def cat(k):
        return torch.cat([a[k] for a in batches])

    t = cat("truth")
    z = cat("now")
    s = dict(
        level=z.std(),
        local=torch.stack([a.std() for a in shape(z)]),
        mean=t.mean(0),
        std=t.std(0),
        delta=(z - cat("old")).std(),
    )
    if any(s[k].min() < 1e-6 for k in ["level", "local", "std", "delta"]):
        raise ValueError("constant")
    return s, batches[:2]


def reads(z, starts):
    return torch.stack(
        [
            read(z, col[:, None], n)[:, 0]
            for col, n in zip(starts.T, C["lengths"], strict=True)
        ],
        1,
    )


def solve(x, y):
    return torch.linalg.solve(
        x.T @ x + C["ridge"] * len(x) * torch.eye(x.shape[1], dtype=x.dtype), x.T @ y
    )


def predict(x, y, other):
    mu = x.mean(0)
    return (other - mu) @ solve(x - mu, y - y.mean(0)) + y.mean(0)


def structural(x, y, mode):
    if mode not in C["modes"]:
        raise ValueError(mode)
    a, b = [v.flatten(0, 1).double() for v in x.chunk(2)]
    s, t = [v.flatten(0, 1).double() for v in y.chunk(2)]
    if mode == "self":
        p, q = predict(a, s, a), predict(b, t, b)
    else:
        p, q = predict(b, t, a), predict(a, s, b)
    return ((F.mse_loss(p, s) + F.mse_loss(q, t)) * 0.5).to(x.dtype)


def robust(e):
    return F.smooth_l1_loss(e, torch.zeros_like(e))


def overlap(p, q, offset):
    return p[:, 1:] - q[:, :-1] - offset


def objective(m, b, s, kind, mode):
    old, now = b["old"], b["now"]
    x = torch.cat([inputs(old), inputs(now), b["masked"]])
    u = m.writer(x, s["level"])
    z = store(u, kind)
    prev, cur, blind = z.chunk(3)
    pred = m.price(torch.cat([prev, cur]), s["level"])
    first, last = pred.chunk(2)
    target = torch.cat([old, now])
    whole = robust((pred - target) / s["level"])
    parts = [
        robust((a - t) / scale)
        for a, t, scale in zip(shape(pred), shape(target), s["local"], strict=True)
    ]
    price = (whole + sum(parts) / 4) * 0.5
    y = (b["truth"] - s["mean"]) / s["std"]
    facts = structural(reads(cur, b["tests"]), y, mode)
    error = (
        m.delta((cur - prev).transpose(1, 2)).transpose(1, 2) - (now - old) / s["delta"]
    )
    shift = robust(error.flatten(1)[:, 1:])
    common = robust(overlap(first, last, b["offset"]) / s["local"][1])
    margin = m.margin(blind, b) * b["sign"]
    pair = F.softplus(-margin / C["temperature"]).mean()
    aux = (pair + shift + common) / 3
    extra = [
        whole,
        *parts,
        pair,
        shift,
        common,
        (margin.sign() * 0.5 + 0.5).mean(),
        (u.abs() > 0.99).float().mean(),
    ]
    return (price, facts, aux), torch.stack(extra).detach()


def gradients(loss, params):
    return torch.stack(
        [
            torch.cat(
                [g.flatten() for g in torch.autograd.grad(v, params, retain_graph=True)]
            )
            for v in loss
        ]
    ).detach()


def calibrate(m, s, sample):
    args = tuple(m.writer.parameters())
    norms = []
    for b in sample:
        for kind in C["stores"]:
            for mode in C["modes"]:
                losses, _ = objective(m, b, s, kind, mode)
                norms.append(gradients(losses, args).norm(dim=1))
    v = torch.stack(norms)
    if not (torch.isfinite(v).all() and v.min() > 0):
        raise ValueError("calibration")
    inv = torch.quantile(v, 0.5, dim=0).reciprocal()
    return inv / inv.sum(), v.tolist()


def train(seed, kind, mode):
    m = model(seed)
    initial = checksum(m.state_dict())
    s, samples = scales()
    weights, norms = calibrate(m, s, samples)
    if initial != checksum(m.state_dict()):
        raise ValueError("calibration mutated parameters")
    opt = torch.optim.AdamW(
        m.parameters(), lr=C["lr"], weight_decay=C["weight_decay"], foreach=False
    )
    g = generator(C["training_seed"])
    digest = hashlib.sha256()
    rows = []
    details = []
    params = tuple(m.writer.parameters())

    def vector():
        return torch.nn.utils.parameters_to_vector(params).detach()

    for step in range(1, C["steps"] + 1):
        warm = C["warmup"]
        ratio = (
            step / warm
            if step <= warm
            else 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (C["steps"] - warm))
        )
        opt.param_groups[0]["lr"] = C["lr"] * ratio
        opt.zero_grad(set_to_none=True)
        b = batch(g, step - 1)
        update_hash(digest, b)
        losses, extra = objective(m, b, s, kind, mode)
        audit = step == 1 or step % 64 == 0
        if audit:
            grads = gradients(losses, params)
            start = vector()
            if grads.norm(dim=1).min() == 0:
                raise ValueError("zero writer gradient")
        obj = torch.stack(losses)
        (obj @ weights).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), C["clip"], error_if_nonfinite=True
        )
        opt.step()
        if audit:
            unit = F.normalize(grads, dim=1)
            details.append(
                dict(
                    step=step,
                    norms=grads.norm(dim=1).tolist(),
                    cosine=(unit @ unit.T).tolist(),
                    change=(grads @ (vector() - start)).tolist(),
                )
            )
        rows.append([*obj.detach().tolist(), *extra.tolist(), float(norm)])
        if step % 96 == 0:
            print(seed, kind, mode, step, rows[-1][:3], flush=True)
    values = torch.tensor(rows)
    if not torch.isfinite(values).all():
        raise ArithmeticError("nonfinite")
    if (values[-64:, -2] > 0.95).all():
        raise ArithmeticError("persistent saturation")
    report = dict(
        seed=seed,
        kind=kind,
        mode=mode,
        stream=digest.hexdigest(),
        initial=initial,
        scales={k: v.tolist() for k, v in s.items()},
        weights=weights.tolist(),
        calibration=norms,
        audits=details,
        first=values[:64].mean(0).tolist(),
        last=values[-64:].mean(0).tolist(),
        clip_rate=(values[:, -1] > C["clip"]).float().mean().item(),
        steps=len(rows),
    )
    return m, opt, report, values
