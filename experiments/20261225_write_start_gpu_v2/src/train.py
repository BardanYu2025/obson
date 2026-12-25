import math
import hashlib
import numpy as np
import torch
from torch import nn
from .identity import CFG
from .model import Model, relative, ortho
from .batches import chunks, epoch

FOLDS = tuple(f"joint.fold.{i}" for i in range(6))


def fingerprint(obj):
    h = hashlib.sha256()

    def walk(value):
        if isinstance(value, torch.Tensor):
            t = value.detach().cpu().contiguous()
            h.update(str((tuple(t.shape), t.dtype)).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(k)
                walk(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                walk(v)
        else:
            h.update(repr(value).encode() + b"|")

    walk(obj.state_dict() if isinstance(obj, nn.Module) else obj)
    return h.hexdigest()


def rate(step):
    if not 1 <= step <= CFG["steps"]:
        raise ValueError(step)
    if step <= CFG["warmup"]:
        return CFG["lr"] * step / CFG["warmup"]
    t = (step - CFG["warmup"]) / (CFG["steps"] - CFG["warmup"])
    return CFG["lr"] * (
        CFG["floor"] + (1 - CFG["floor"]) * (0.5 + 0.5 * math.cos(math.pi * t))
    )


def initialize(seed, device):
    torch.manual_seed(seed)
    net = Model().to(device)
    params = [p for group in net.groups() for p in group]
    assert len(set(map(id, params))) == len(params) == len(list(net.parameters()))
    assert sum(p.numel() for p in params) == 43361380
    opt = {
        "price": torch.optim.AdamW(
            params, lr=CFG["lr"], weight_decay=CFG["weight_decay"], foreach=False
        )
    }
    return net, opt


def addresses(data, seed):
    rows = np.concatenate(epoch(data, seed, 0))
    result = rows[rows[:, 1] == 512][: CFG["cal_windows"]]
    assert len(result) == 96
    return result


@torch.no_grad()
def align(net, data, rows):
    # Estimate once for the pair. Both arms share the same offline computation.
    d = next(net.parameters()).device
    assert (rows[:, 1] == 512).all() and len(rows) == 96
    g = torch.Generator().manual_seed(3417)
    h = []
    q = ortho(net.joint.time)
    for u, lens, _ in chunks(data.tape, rows, 2048):
        x, valid, _, _ = relative(
            torch.from_numpy(u).to(d), torch.from_numpy(lens).to(d)
        )
        h.append((q @ net.hidden(x, valid)).cpu())
    v = torch.cat(h)
    mats, trace = {}, []
    for i, k in enumerate(FOLDS):
        y = v.reshape(-1, 1024).double()
        val, b = torch.linalg.eigh(y.T @ y)
        rot = ortho(torch.randn(512, 512, dtype=torch.float64, generator=g))
        w = (b[:, -512:] @ rot).float().contiguous()
        err = float((w.T @ w - torch.eye(512)).abs().max())
        assert err < 2e-5 and torch.isfinite(val).all() and val.sum() > 0
        mats[k] = w
        trace.append(
            dict(energy=float(val[-512:].sum() / val.sum()), orthogonality=err)
        )
        v = v.reshape(len(v), -1, 1024) @ w
    return mats, trace


@torch.no_grad()
def apply_start(net, opt, arm, matrices):
    if arm not in CFG["arms"] or set(matrices) != set(FOLDS) or opt["price"].state:
        raise ValueError("invalid start")
    if arm == "B":
        for k in FOLDS:
            net.get_parameter(k).copy_(matrices[k])
    return fingerprint(net)


def certify(seed, dev, mats):
    a, oa = initialize(seed, dev)
    b, ob = initialize(seed, dev)
    assert fingerprint(a) == fingerprint(b)
    hashes = {"A": apply_start(a, oa, "A", mats), "B": apply_start(b, ob, "B", mats)}
    pa, pb = a.state_dict(), b.state_dict()
    diff = [k for k in pa if not torch.equal(pa[k], pb[k])]
    assert diff == list(FOLDS) and fingerprint(oa["price"].state_dict()) == fingerprint(
        ob["price"].state_dict()
    )
    assert all(torch.equal(pb[k].cpu(), mats[k]) for k in FOLDS)
    assert all(
        a.get_parameter(k).requires_grad and b.get_parameter(k).requires_grad
        for k in FOLDS
    )
    shared = [
        fingerprint({k: v for k, v in p.items() if k not in FOLDS}) for p in (pa, pb)
    ]
    assert shared[0] == shared[1]
    return dict(
        init=hashes,
        shared=shared[0],
        different=diff,
        adam=fingerprint(oa["price"].state_dict()),
    )


def residual(y, x, valid):
    e = (y - x) * valid[..., None]
    return torch.stack((e.abs().sum(), (e[..., 1:] - e[..., :1]).abs().sum()))


def factor_tuple(ts):
    return ts[0], ts[1:7], ts[7:]


def backward(net, data, rows, budget):
    # Compute QR once per logical step. Sum the microbatch derivatives at the matrix
    # interface before taking a single vector-Jacobian product through the QR.
    d = next(net.parameters()).device
    net.zero_grad(set_to_none=True)
    t, b, v = net.joint.matrices()
    factors = [t, *b, *v]
    leaf = [f.detach().requires_grad_() for f in factors]
    mats = factor_tuple(leaf)
    count = int(7 * rows[:, 1].sum() - len(rows))
    vals = torch.zeros(2, device=d)
    for prices, lens, _ in chunks(data.tape, rows, budget):
        x, valid, _, _ = relative(
            torch.from_numpy(prices).to(d), torch.from_numpy(lens).to(d)
        )
        h = net.hidden(x, valid)
        z = net.joint.pack(h, mats)
        y = net.decode(z, mats, valid)
        value = residual(y, x, valid)
        (value.sum() / count).backward()
        vals += value.detach() / count
    torch.autograd.backward(factors, [t.grad for t in leaf])
    return vals


def update(net, opt, data, rows, budget, step, audit=False):
    step_lr = rate(step)
    op = opt["price"]
    op.param_groups[0]["lr"] = step_lr
    val = backward(net, data, rows, budget)
    groups = net.groups()
    norms = [
        torch.nn.utils.clip_grad_norm_(g, CFG["clip"], error_if_nonfinite=True)
        for g in groups
    ]
    if audit:
        before = [[p.detach().clone() for p in g] for g in groups]
    op.step()
    result = dict(
        step=step,
        lr=step_lr,
        loss=val.tolist(),
        gradient=[float(n) for n in norms],
        clip=[min(1.0, CFG["clip"] / (float(n) + 1e-6)) for n in norms],
        bars=int(rows[:, 1].sum()),
        fields=int(7 * rows[:, 1].sum() - len(rows)),
        windows=len(rows),
        address=hashlib.sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest(),
    )
    if not all(math.isfinite(x) for x in result["loss"]):
        raise FloatingPointError(step)
    if audit:
        result["delta"] = [
            float(
                torch.stack([(p.detach() - u).square().sum() for p, u in zip(g, b)])
                .sum()
                .sqrt()
            )
            for g, b in zip(groups, before)
        ]
        assert all(math.isfinite(a) and a > 0 for a in result["delta"])
    return result
