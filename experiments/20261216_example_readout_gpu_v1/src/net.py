"""Shared reader. No group, product, answer, future or calendar input."""

import torch
from torch import nn
from torch.nn import functional as F
from .encoding import decode_inputs


class Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.finish = nn.Linear(64, 64)
        self.ff = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64)
        )
        angle = torch.arange(512)[:, None] * (10000.0 ** (-torch.arange(8).float() / 8))
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())

    def heads(self, x):
        return x.reshape(len(x), x.shape[1], 4, 16).transpose(1, 2)

    def rotate(self, x, start):
        a, b = x[..., ::2], x[..., 1::2]
        c = self.cos[start : start + x.shape[2]]
        s = self.sin[start : start + x.shape[2]]
        return torch.stack([a * c - b * s, b * c + a * s], -1).flatten(-2)

    def forward(self, x, earlier=None):
        z = self.norm(x)
        if earlier is None:
            q, k, v = self.qkv(z).chunk(3, -1)
            start = 0
        else:
            start = earlier.shape[1]
            q = self.qkv(z)[:, :, :64]
            k, v = self.qkv(self.norm(earlier))[:, :, 64:].chunk(2, -1)
        q = self.rotate(self.heads(q), start)
        k = self.rotate(self.heads(k), 0)
        # Explicit FP32 scaled attention. No stochastic dropout or kernel selection.
        prob = torch.softmax((q @ k.transpose(-1, -2)) * 0.25, dim=-1)
        result = (prob @ self.heads(v)).transpose(1, 2).reshape_as(x)
        x = x + self.finish(result)
        return x + self.ff(x)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(5, 64)
        self.convolution = nn.Linear(64 * 3, 64)
        self.blocks = nn.Sequential(Rotary(), Rotary())
        self.cross = Rotary()
        self.mix = nn.LayerNorm(64)
        self.act = nn.Linear(64, 4)
        nn.init.constant_(self.act.bias, -3.0)
        self.tau = nn.Parameter(torch.tensor([0.5, 1.0, 2.0, 4.0]).log())
        self.val = nn.Linear(64, 128)
        self.time = nn.Linear(66, 32)
        self.register_buffer("prefix", torch.ones(512, 512).tril(-1))
        self.condition = nn.Linear(256, 64)
        self.price = nn.Linear(64, 3)
        self.delta = nn.Linear(256, 6, bias=False)
        self.impute = nn.Linear(64, 3)
        self.relation = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 4))

    def local(self, part):
        x = self.project(part)
        pad = torch.cat([x.new_zeros(len(x), 2, 64), x], 1)
        return self.blocks(
            x + F.silu(self.convolution(torch.cat([x, pad[:, 1:-1], pad[:, :-2]], -1)))
        )

    def read(self, code, split=None, hole=None):
        if code.ndim != 2 or not 1 <= code.size(1) <= 512:
            raise ValueError("length")
        b, n = code.shape
        m = n // 2 if split is None else split
        if not 0 <= m < n:
            raise ValueError("bad split")
        a = decode_inputs(code)
        valid = a.new_ones(b, n, 1)
        if hole is not None:
            lo, size = hole
            hi = lo + size
            if not 0 < lo < hi < n:
                raise ValueError("mask")
            valid[:, lo:hi] = 0
            c = a[:, :, 0:1]
            c = torch.cat(
                [
                    c[:, :lo],
                    torch.zeros_like(c[:, lo:hi]),
                    c[:, hi:] - c[:, hi : hi + 1],
                ],
                1,
            )
        else:
            c = a[:, :, 0:1] - a[:, :1, 0:1]
        flag = (
            (torch.arange(n, device=code.device) >= m)
            .float()[None, :, None]
            .expand(b, -1, 1)
        )
        x = torch.cat([torch.asinh(c), a[:, :, 1:] / 3, valid, flag], -1)
        # Independent encodings. A never attends to B; B reads A once.
        if m:
            if 2 * m == n:
                early, late = self.local(torch.cat([x[:, :m], x[:, m:]], 0)).chunk(2, 0)
            else:
                early, late = self.local(x[:, :m]), self.local(x[:, m:])
            h = torch.cat([early, self.cross(late, early)], 1)
        else:
            h = self.local(x)
        h = self.mix(h)
        # Four physical-position bins. Handle empty bins explicitly at cold start.
        pos = torch.arange(n, device=x.device, dtype=x.dtype)[None, :, None].expand(
            b, -1, 1
        )
        time = self.time(
            torch.cat([h, pos / max(n - 1, 1), torch.full_like(pos, n / 512)], -1)
        )
        bins = []
        for j in range(4):
            lo, hi = j * n // 4, (j + 1) * n // 4
            bins.append(time[:, lo:hi].mean(1) if hi > lo else time.new_zeros(b, 32))
        fixed = torch.stack(bins, 1)
        # Strict prefix excludes the current rate. Matrix form avoids floating
        # CUDA cumsum under deterministic mode. Zero rate on an occluded row.
        rate = torch.sigmoid(self.act(h)) * valid
        age = self.prefix[:n, :n] @ rate
        tau = self.tau.clamp(-5, 7).exp()
        weight = rate * torch.exp(-age / tau)
        v = self.val(h).reshape(b, n, 4, 32)
        events = (weight.unsqueeze(-1) * v).sum(1) / (1 + weight.sum(1).unsqueeze(-1))
        z = F.normalize(torch.cat([fixed, events], 1).flatten(1), dim=1)
        return z, h, rate

    def conditioned(self, h, z):
        return F.silu(h + self.condition(z)[:, None, :])

    def reconstruct(self, code, ctx):
        # Estimate relative prices from the same stored input plus learned corrections.
        base = decode_inputs(code)
        dc, u, low = self.price(ctx).unbind(-1)
        close = base[..., 0] + dc
        close = close - close[:, :1]
        high = close + (base[..., 1] + u).clamp_min(0)
        bottom = close - (base[..., 2] + low).clamp_min(0)
        prior = torch.cat([close[:, :1], close[:, :-1]], 1)
        return torch.stack([close, high, bottom, prior.clamp(min=bottom, max=high)], 2)
