"""CPU synthetic only. n individual tokens and one shared summary token."""

import torch
from torch import nn
from torch.nn import functional as F


def coords(q, seen):
    # log price measured in training units. The anchor is never passed to the network.
    ref = seen.long().argmax(1)
    anchor = q[torch.arange(len(q)), ref, 0][:, None, None]
    return torch.where(seen[..., None], q - anchor, 0.0), anchor


def rotation(x, phase):
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = phase.cos(), phase.sin()
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


def bias(p, valid, kind):
    # Two free heads, two price heads; same time RoPE in every variant.
    p = p[:, None, :]
    delta = p[..., None] - p[:, :, None, :]
    scaled = delta / p.new_tensor([1.5, 6.0])[None, :, None, None]
    if kind == "kernel":
        a = -0.5 * scaled.square()
    elif kind == "rotation":
        a = scaled.cos() - 1
    elif kind == "time":
        a = torch.zeros_like(scaled)
    else:
        raise ValueError(kind)
    ok = valid[:, None, :, None] & valid[:, None, None, :]
    a = torch.where(ok, a, 0.0)
    return torch.cat([torch.zeros_like(a), a], 1)


class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x, t, b):
        batch, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(batch, n, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(
            rotation(q, t), rotation(k, t), v, attn_mask=b
        )
        x = x + self.out(a.transpose(1, 2).reshape(batch, n, d))
        return x + self.ff(x)


class Net(nn.Module):
    def __init__(self, d=48, depth=2, m=16):
        super().__init__()
        self.input = nn.Linear(4, d)
        self.hidden = nn.Parameter(torch.randn(d) * 0.1)
        self.summary = nn.Parameter(torch.randn(d) * 0.1)
        self.stack = nn.ModuleList([Layer(d) for _ in range(depth)])
        self.proj = nn.Linear(d, m)
        self.price = nn.Linear(m, 4)
        self.diff = nn.Linear(m, 4, bias=False)
        self.path = nn.Linear(m, 512 * 4)
        self.register_buffer(
            "omega", 1e4 ** (-torch.arange(0, d // 4, 2).float() / (d // 4))
        )

    def forward(self, q, seen, kind, offset=0):
        x, _ = coords(q, seen)
        h = torch.where(seen[..., None], self.input(x / 8), self.hidden)
        h = torch.cat([h, self.summary.expand(len(h), 1, -1)], 1)
        b = bias(
            F.pad(x[..., 3], (0, 1)),
            F.pad(seen, (0, 1), value=False),
            kind.removesuffix("_off"),
        )
        t = (torch.arange(h.size(1), device=h.device) + offset)[:, None] * self.omega
        for layer in self.stack:
            h = layer(h, t, b)
        return self.proj(h).half().float()


def match(a, b):
    logits = F.normalize(a) @ F.normalize(b).T / 0.12
    t = torch.arange(len(a))
    return (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t)) / 2


def objective(m, kind, q, mask):
    old, x = q[:, :-1], q[:, 1:]
    full = torch.ones_like(mask)
    z = m(torch.cat([old, x, x, x]), torch.cat([full, full, mask, ~mask]), kind)
    pre, live, a, b = z.chunk(4)
    target = x - x[:, 0:1, :1]
    y = m.price(live[:, :-1])
    bar = F.smooth_l1_loss(y, target) + F.smooth_l1_loss(
        y.diff(dim=1), target.diff(dim=1)
    )
    delta = m.diff(live[:, -1] - pre[:, -1])
    change = F.smooth_l1_loss(delta, x[:, -1] - old[:, -1])
    fill = []
    for code, show in [(a, mask), (b, ~mask)]:
        _, ref = coords(x, show)
        err = F.smooth_l1_loss(m.price(code[:, :-1]), x - ref, reduction="none")
        fill.append((err * (~show)[..., None]).sum() / (4 * (~show).sum()))
    sim = (
        match(live[:, -1], a[:, -1])
        + match(live[:, -1], b[:, -1])
        + match(a[:, -1], b[:, -1])
    ) / 3
    # Absolute level removed, a single positive RMS for all OHLC. Uniform
    # rescalings do not change the target. No reconstruction from the local rows.
    shape = target - target.mean(1, keepdim=True)
    shape = shape / shape.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-5)
    whole = live[:, -1]
    if kind.endswith("_off"):
        whole = whole.detach()
    path = F.mse_loss(m.path(whole).reshape_as(shape), shape)
    return torch.stack([bar, change, sum(fill) / 2, sim, path])
