"""One paired full-batch optimization. No development features or evaluators here."""

import math

import torch
from torch.nn import functional as F

from .frozen import fingerprint
from .identity import CFG, atomic

HEADS = ("mean", "min")


def store(path, obj):
    with atomic(path) as tmp:
        with tmp.open("wb") as f:
            torch.save(obj, f)


def cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(cpu(v) for v in obj)
    return obj


def initial(dim, seed):
    g = torch.Generator().manual_seed(CFG["head_seed"] + seed)
    return [
        torch.randn(dim, 384, generator=g) * (0.01 * math.sqrt(253 / dim)),
        torch.zeros(384),
    ]


def optimizer(init, device):
    params = [p.to(device, copy=True).requires_grad_() for p in init]
    return params, torch.optim.AdamW(
        params, lr=CFG["lr"], weight_decay=CFG["decay"], foreach=False
    )


def logits(pair, x, name):
    w, b = pair
    a = (x @ w + b).view(len(x), 192, 2)
    assert name in HEADS
    return (a.mean(-1) if name == "mean" else a.amin(-1)), a


def step(params, opt, x, target, name, observe):
    opt.zero_grad(set_to_none=True)
    s, a = logits(params, x, name)
    loss = F.binary_cross_entropy_with_logits(s, target)
    loss.backward()
    if observe:
        with torch.no_grad():
            win = (
                (a[:, :, 0] < a[:, :, 1]).float()
                + 0.5 * (a[:, :, 0] == a[:, :, 1]).float()
            ).mean(0)
            energy = sum(p.grad.reshape(-1, 192, 2).square().sum(0) for p in params)
            info = dict(
                before_loss=float(loss.detach()),
                first_lower=float(win.mean()),
                first_per_question=win.tolist(),
                rare_branch_questions=int(((win < 0.01) | (win > 0.99)).sum()),
                gradient_norms=energy.sum(0).sqrt().tolist(),
                zero_gradient_branches=int((energy == 0).sum()),
                saturation=float((s.abs() > 12).float().mean()),
            )
    opt.step()
    return info if observe else None


def fit(x, y, seed, points=None):
    # Fit statistics on this subset only. The parent write normalization stays frozen.
    assert x.ndim == 2 and not x.requires_grad and x.dtype == torch.float32
    assert (
        y.shape == (len(x), 192)
        and not y.requires_grad
        and torch.isin(
            y, torch.tensor([-1, 0, 1], device=y.device, dtype=y.dtype)
        ).all()
    )
    points = CFG["curve"] if points is None else points
    init = initial(x.size(1), seed)
    norm = x.mean(0)
    scale = (x - norm).square().mean().sqrt()
    if not torch.isfinite(scale) or not scale > 0:
        raise ValueError("Invalid RMS")
    u = (x - norm) / scale
    target = (1 + y.float()) * 0.5
    states = {name: optimizer(init, x.device) for name in HEADS}
    assert all(fingerprint(v[0]) == fingerprint(init) for v in states.values())
    assert all(
        a.data_ptr() != b.data_ptr()
        for a, b in zip(*(v[0] for v in states.values()), strict=True)
    )
    snapshots = {}
    log = {}
    for i in range(1, points[-1] + 1):
        observe = i in points or i == 1
        if observe:
            log[i] = {}
        for name, (p, opt) in states.items():
            note = step(p, opt, u, target, name, observe)
            if observe:
                if not all(bool(torch.isfinite(a).all()) for a in p):
                    raise FloatingPointError(name)
                log[i][name] = note
        if i in points:
            snapshots[i] = {name: cpu(v[0]) for name, v in states.items()}
    for p, opt in states.values():
        assert all(float(opt.state[a]["step"]) == points[-1] for a in p)
    return dict(
        init=fingerprint(init),
        moments=cpu([norm, scale]),
        trace=log,
        final=snapshots[points[-1]],
        steps=points[-1],
        optim={name: cpu(opt.state_dict()) for name, (_, opt) in states.items()},
    ), snapshots


@torch.no_grad()
def predict(params, moments, x, name):
    mu, rms = (a.to(x.device) for a in moments)
    return logits([a.to(x.device) for a in params], (x - mu) / rms, name)[0]


def continuation(payload, device):
    # A disposable next-step check on a training witness. Never updates the saved heads.
    x, y = payload["witness"]
    m, s = (a.to(device) for a in payload["moments"])
    u = (x.to(device) - m) / s
    out = {}
    for name in HEADS:
        p, opt = optimizer(payload["final"][name], device)
        opt.load_state_dict(cpu(payload["optim"][name]))
        assert all(float(opt.state[a]["step"]) == payload["steps"] for a in p)
        v = logits(p, u, name)[0].detach()
        step(p, opt, u, (1 + y.to(device).float()) / 2, name, False)
        out[name] = fingerprint([v, p, opt.state_dict()])
    return out


def attest(payload, x, y, device):
    payload["witness"] = cpu([x[:16], y[:16]])
    payload["next"] = continuation(payload, device)


def replay(path, device):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    assert continuation(payload, device) == payload["next"]
    return payload["identity"]
