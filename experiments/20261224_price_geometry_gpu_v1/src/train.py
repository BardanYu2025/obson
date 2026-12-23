"""One price update and three simultaneous independent price-relation probes."""

import copy
import math
import hashlib
import numpy as np
import torch
from torch import nn
from .net import State, relative
from .transport import Map, limit
from .identity import CFG
from .batches import chunks

ARMS = tuple(CFG["probes"])
SPANS = CFG["spans"]
TAGS = [(j, h) for j, s in enumerate(SPANS) for _ in range(512 // s) for h in range(2)]


def targets(x, lens):
    # Newest complete segment first within each scale. Chronological within it.
    y = x.new_zeros((len(x), 126))
    keep = torch.zeros_like(y, dtype=torch.bool)
    col = 0
    for span in SPANS:
        size = x.size(1) // span
        if size:
            z = x[:, -size * span :].reshape(len(x), size, 4, span // 4, 4).flip(1)
            extrema = torch.stack((z[..., 1].amax(-1), -z[..., 2].amin(-1)), dim=-1)
            a, b, c, d = extrema.unbind(2)
            overlap = (
                torch.minimum(torch.maximum(a, b), torch.maximum(c, d))
                - torch.maximum(torch.minimum(a, b), torch.minimum(c, d))
            ).relu()
            y[:, col : col + size * 2] = (
                torch.sign(a - b) * torch.sign(c - d) * overlap
            ).flatten(1)
            mask = lens[:, None] >= torch.arange(1, size + 1, device=x.device) * span
            keep[:, col : col + size * 2] = (
                mask[:, :, None].expand(-1, -1, 2).flatten(1)
            )
        col += 1024 // span
    return y, keep


class System(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.price = State()
        self.change = Map()
        self.fixed = copy.deepcopy(self.change).requires_grad_(False)
        head = nn.Linear(4094, 126)
        self.head = nn.ModuleDict({name: copy.deepcopy(head) for name in ARMS})
        self.register_buffer(
            "scale_index", torch.tensor([j for j, h in TAGS]), persistent=False
        )
        self.register_buffer(
            "side_index", torch.tensor([h for j, h in TAGS]), persistent=False
        )

    def features(self, m):
        m = m.detach()
        return dict(direct=m, fixed=self.fixed(m), learned=self.change(m))

    def linearized(self, m):
        def f(op, x):
            return (x @ limit(op.q.weight).T) @ limit(op.v.weight).T

        a, b = m.chunk(2, dim=1)
        u = a + f(self.change.f, b)
        return torch.cat((u, b + f(self.change.g, u)), 1)

    def losses(self, m, y, mask, k, scale):
        scale_at = scale[k[:, None], self.scale_index, self.side_index]
        # Each span and each side has its own denominator across the entire update.
        # High and low share validity, including on short windows.
        byscale = torch.stack(
            [part.sum() for part in mask.split([1024 // s for s in SPANS], dim=1)]
        )
        inv = 1 / (byscale.clamp_min(1).float() * (byscale > 0).sum().clamp_min(1))
        weights = mask.float() * inv[self.scale_index]
        loss = {}
        for name, h in self.features(m).items():
            err = (self.head[name](h) - y) / scale_at
            loss[name] = (weights * err.square()).sum()
        return loss

    def groups(self):
        return dict(
            price=list(self.price.parameters()),
            change=list(self.change.parameters()),
            **{s: list(self.head[s].parameters()) for s in ARMS},
        )


def initialize(seed, device):
    net = System(seed).to(device)
    groups = net.groups()
    ids = [id(p) for g in groups.values() for p in g]
    assert len(set(ids)) == len(ids) and set(ids) == {
        id(p) for p in net.parameters() if p.requires_grad
    }
    counts = {k: sum(p.numel() for p in g) for k, g in groups.items()}
    assert list(counts.values()) == [8674308, 2096128, 515970, 515970, 515970]
    assert len({fingerprint(h) for h in net.head.values()}) == 1 and fingerprint(
        net.change
    ) == fingerprint(net.fixed)
    optim = {
        k: torch.optim.AdamW(v, lr=CFG["lr"], weight_decay=0.0, foreach=False)
        for k, v in groups.items()
    }
    return net, optim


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
    a = CFG["warmup"]
    t = (step - a) / (CFG["steps"] - a)
    return CFG["lr"] * (
        step / a
        if step <= a
        else CFG["floor"] + (1 - CFG["floor"]) * (0.5 + 0.5 * math.cos(math.pi * t))
    )


def price_errors(bp, x, mask):
    valid = mask[:, :, None].expand_as(x).clone()
    valid[:, :, 0] = mask.long().cumsum(1) > 1
    return (bp - x).abs() * valid


def backward(net, data, rows, budget, audit=False):
    net.zero_grad(set_to_none=True)
    dev = next(net.parameters()).device
    denom = int(4 * rows[:, 1].sum() - len(rows))
    packed = []
    price = torch.zeros((), device=dev)
    for raw, lengths, k in chunks(data.tape, rows, budget):
        n = torch.as_tensor(lengths.copy(), device=dev)
        q = torch.as_tensor(raw, device=dev)
        x, valid, _ = relative(q, n)
        m = net.price.encode(x, valid)
        bp = net.price.decode(m, valid)
        loss = price_errors(bp, x, valid).sum() / denom
        loss.backward()
        price += loss.detach()
        y, mask = targets(x, n)
        packed.append((m.detach(), y, mask, torch.as_tensor(k.copy(), device=dev)))
    p = list(net.price.parameters())
    if audit:
        assert all(v.grad is not None for v in p)
        before = [v.grad.clone() for v in p]
        assert all(
            v.grad is None
            for name, g in net.groups().items()
            if name != "price"
            for v in g
        )
    merged = [torch.cat(t) for t in zip(*packed, strict=True)]
    scale = torch.as_tensor(data.scale, device=dev, dtype=torch.float32)
    losses = net.losses(*merged, scale)
    torch.stack(list(losses.values())).sum().backward()
    if audit:
        assert all(torch.equal(a, b.grad) for a, b in zip(before, p, strict=True))
        assert all(v.grad is None for v in net.fixed.parameters())
        assert all(
            all(v.grad is not None and torch.isfinite(v.grad).all() for v in g)
            for g in net.groups().values()
        )
        assert all(float(v.grad.norm()) > 0 for v in net.change.parameters())
        assert merged[2].any(0).all()
    return dict(price=price, **{k: v.detach() for k, v in losses.items()})


def update(net, opt, data, rows, budget, step, audit=False):
    losses = backward(net, data, rows, budget, audit)
    norms = {
        k: torch.nn.utils.clip_grad_norm_(g, CFG["clip"], foreach=False)
        for k, g in net.groups().items()
    }
    vals = torch.stack([*losses.values(), *norms.values()]).tolist()
    if not np.isfinite(vals).all():
        raise FloatingPointError("loss/gradient, no update committed")
    lr = rate(step)
    for o in opt.values():
        for group in o.param_groups:
            group["lr"] = lr
        o.step()
    return dict(
        step=step,
        lr=lr,
        loss=dict(zip(losses, vals[:4])),
        gradient=dict(zip(norms, vals[4:])),
    )
