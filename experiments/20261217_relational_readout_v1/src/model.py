"""Per-bar encoder and a single stand-alone code. No externally defined market class."""

import torch
from torch import nn
from torch.nn import functional as F


def rotate(x, trig):
    a, b = x[..., ::2], x[..., 1::2]
    c, s = trig.unbind(-1)
    return torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)


class Layer(nn.Module):
    def __init__(self, d, heads, index):
        super().__init__()
        self.heads = heads
        self.w = d // heads
        assert d == self.w * heads and self.w % 2 == 0
        self.gap = 0 if index % 2 else 4 ** (index // 2)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(3 * d, d) if self.gap else nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d)
        )
        pos = torch.arange(512, dtype=torch.double)[:, None]
        angle = pos * 10000.0 ** (
            -torch.arange(0, self.w, 2, dtype=torch.double) / self.w
        )
        self.register_buffer("trig", torch.stack((angle.cos(), angle.sin()), -1))

    def forward(self, x):
        h = self.norm(x)
        k = self.gap
        if k:
            pad = torch.zeros_like(h[:, :k])
            left = torch.cat((pad, h[:, :-k]), 1)
            right = torch.cat((h[:, k:], pad), 1)
            v = F.gelu(self.proj(torch.cat((left, h, right), -1)))
        else:
            q, k, v = (
                self.proj(h)
                .view(len(h), 512, 3, self.heads, self.w)
                .permute(2, 0, 3, 1, 4)
            )
            v = F.scaled_dot_product_attention(
                rotate(q, self.trig), rotate(k, self.trig), v
            )
            v = v.transpose(1, 2).reshape_as(h)
        x = x + self.out(v)
        return x + self.ff(x)


def clock():
    t = (torch.arange(512, dtype=torch.float64) + 0.5) / 512
    return (
        2.0**0.5 * torch.cos(torch.pi * t[:, None] * torch.arange(1, 17)[None, :])
    ).float()


def split(x, n):
    # Only the visible quarters enter the online encoder, explicitly blank all gaps at restarts.
    raw = x.reshape(len(x), 512 // n, n, 4)
    k = n // 4
    visible = torch.zeros_like(raw)
    visible[:, :, :k] = raw[:, :, :k]
    visible[:, :, -k:] = raw[:, :, -k:]
    visible[:, :, 0, 0] = visible[:, :, -k, 0] = 0.0
    chosen = raw[:, :, 3 * k // 2 : 5 * k // 2].clone()
    chosen[:, :, 0, 0] = 0.0
    mask = torch.zeros_like(visible[..., :1])
    mask[:, :, :k] = mask[:, :, -k:] = 1.0
    return visible.reshape_as(x), mask.flatten(1, 2), chosen


def similarity(x, y):
    s = metric(x) @ metric(y).T / 0.12
    idx = torch.arange(len(s))
    return 0.5 * (F.cross_entropy(s, idx) + F.cross_entropy(s.T, idx))


class Record(nn.Module):
    def __init__(self, d=32, depth=2, heads=1):
        super().__init__()
        self.register_buffer("time", clock())
        self.inp = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.Sequential(*(Layer(d, heads, i) for i in range(depth)))
        self.read = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 12, bias=False))
        self.decode = nn.Linear(16, 4)
        self.float()

    def encode(self, x, observed=None):
        if observed is None:
            observed = torch.ones_like(x[..., :1])
        v = torch.cat([x.asinh(), observed], -1).float()
        h = self.read(self.blocks(self.inp(v)))
        return self.time.T @ torch.cat([v[..., :4], h], -1) / 512.0

    def approximate(self, z):
        return self.decode(self.time @ z)

    def pack(self, x):
        if x.dtype != torch.float64 or x.shape[1:] != (512, 4):
            raise ValueError("FP64 required")
        z = self.encode(x)
        # CPU computation of the residual uses the exact represented FP32 state and FP64 decoder.
        y = self.lift(z)
        return z, x - y

    def lift(self, z):
        return F.linear(
            self.time.double() @ z.double(),
            self.decode.weight.double(),
            self.decode.bias.double(),
        ).sinh()

    def restore(self, z, residual):
        return residual + self.lift(z)


READ = "mix"


def metric(z):
    if READ == "learned":
        return F.normalize(z[..., 4:].flatten(1))
    if READ == "fixed":
        return F.normalize(z[..., :4].flatten(1))
    if READ != "mix":
        raise ValueError(READ)
    # One 256-D vector. Protect the original relative field projections as a residual path.
    return torch.cat(
        [F.normalize(z[..., :4].flatten(1)), F.normalize(z[..., 4:].flatten(1))], -1
    ) * (0.5**0.5)


def relations(z):
    v = metric(z)
    g = v @ v.T
    mask = ~torch.eye(len(v), dtype=torch.bool)
    s = g[mask].view(len(v), -1)
    return s - s.mean(1, keepdim=True)


def disagreement(a, b):
    x, y = relations(a), relations(b)
    return 1.0 - 2.0 * (x * y).sum() / (
        x.square().sum() + y.square().sum() + 1.0e-5 * x.numel()
    )


class Learner(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.state = Record(**kw)
        self.delta = nn.Linear(256, 4, bias=False)

    def terms(self, old, x, twin, n, on):
        visible, m, held = split(x, n)
        ok = torch.ones_like(m)
        a, b, c, p = self.state.encode(
            torch.cat((old, x, visible, twin)), torch.cat([ok, ok, m, ok])
        ).chunk(4)
        full = self.state.approximate(b)
        target = x.asinh().float()
        clean = F.smooth_l1_loss(full, target)
        move = F.smooth_l1_loss(
            self.delta((b - a).flatten(1) * 512.0),
            target[:, -1] - old[:, 0].asinh().float(),
        )
        k = n // 4
        rec = (
            self.state.approximate(c)
            .reshape(len(x), -1, n, 4)[:, :, 3 * k // 2 : 5 * k // 2]
            .clone()
        )
        rec[:, :, 0, 0] = 0.0
        fill = F.smooth_l1_loss(rec, held.asinh().float())
        sim = similarity(b, c)
        sync = similarity(b, p)
        rel = disagreement(b, p)
        # detach only the last scalar BEFORE stacking. Other terms still have a graph.
        return torch.stack((clean, move, fill, sim, sync, rel if on else rel.detach()))
