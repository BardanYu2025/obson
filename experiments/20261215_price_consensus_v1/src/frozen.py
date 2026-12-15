"""Read-only state-dict adapter. No training heads or access to previous experiment source."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .reader import STORED, TREE


def rope(v):
    t = torch.arange(v.shape[-2], device=v.device).float()
    angle = t[:, None] * torch.exp(
        -math.log(10000) * torch.arange(0, 64, 2, device=v.device) / 64
    )
    x, y = v[..., ::2], v[..., 1::2]
    a, b = angle.cos().to(v.dtype), angle.sin().to(v.dtype)
    return torch.stack((x * a - y * b, y * a + x * b), -1).flatten(-2)


class Feed(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(256, 1536, bias=False)
        self.down = nn.Linear(768, 256, bias=False)

    def forward(self, x):
        a, b = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(a) * b).float()


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(256)
        self.qkv = nn.Linear(256, 768, bias=False)
        self.proj = nn.Linear(256, 256, bias=False)
        self.post = nn.RMSNorm(256)
        self.ff = Feed()

    def forward(self, x):
        q, k, v = (
            self.qkv(self.norm(x)).reshape(len(x), -1, 3, 4, 64).permute(2, 0, 3, 1, 4)
        )
        values = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + 0.25 * self.proj(values.transpose(1, 2).flatten(-2)).float()
        return x + 0.25 * self.ff(self.post(x))


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(6, 256)
        self.stem = nn.Sequential(nn.Linear(6, 128), nn.SiLU(), nn.Linear(128, 256))
        self.local = nn.ModuleList(
            [nn.Conv1d(256, 256, 2, dilation=d) for d in [1, 2, 4]]
        )
        self.blocks = nn.Sequential(*[Attention() for _ in range(8)])
        self.norm = nn.RMSNorm(256)

    def forward(self, x):
        h = self.linear(x).float() + self.stem(x).float()
        y = h
        for layer in self.local:
            u = layer(F.pad(y.transpose(1, 2), (layer.dilation[0], 0)))
            y = y + F.silu(u.transpose(1, 2)).float()
        return self.norm(self.blocks(y) + h)


def ordered(logits):
    a, b, c = logits.sigmoid().permute(3, 0, 2, 1).contiguous().unbind(0)
    before = a.cummax(-1).values[..., :-1]
    after = c.flip(-1).cummax(-1).values.flip(-1)[..., 1:]
    ab = torch.minimum(before, b[..., 1:])
    bc = torch.minimum(b[..., :-1], after)
    abc = torch.minimum(torch.minimum(before[..., :-1], after[..., 1:]), b[..., 1:-1])
    return torch.stack([v.amax(-1) for v in (a, b, c, ab, bc, abc)], -1)


class FrozenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = Features()
        self.scores = nn.Linear(256, 96)
        self.values = nn.Linear(256, 192)
        self.energy = nn.Sequential(nn.Linear(257, 128), nn.SiLU(), nn.Linear(128, 64))
        self.read = nn.Sequential(
            nn.LayerNorm(192),
            nn.Linear(192, 192),
            nn.LayerNorm(192, elementwise_affine=False),
        )

    def interval(self, x):
        lo = x[:, :, 2].amin(1)
        span = x[:, :, 1].amax(1) - lo
        q = (x - lo[:, None, None]) / span.clamp_min(1e-8)[:, None, None]
        gap = F.pad(q[:, 1:, 0] - q[:, :-1, 3], (1, 0))
        valid = torch.ones_like(gap)
        valid[:, 0] = 0
        h = self.trunk(
            torch.cat([q, gap.unsqueeze(-1), valid.unsqueeze(-1)], -1).float()
        )
        logit = self.scores(h).unflatten(-1, (32, 3)).float()
        attention = (0.8 * logit.softmax(1) + 0.2 / logit.shape[1]).unsqueeze(-1)
        values = self.values(h).unflatten(-1, (32, 3, 2)).float()
        u = (attention * values).sum(1).flatten(-2) + (ordered(logit) - 0.5)
        shape = self.read(u.flatten(1)).float()
        energy = self.energy(
            torch.cat([h.mean(1), span.float().log1p()[:, None]], 1)
        ).float()
        return torch.cat([shape, energy], 1).half().float()

    @torch.no_grad()
    def forward(self, x):
        if x.dtype != torch.float64 or x.shape[1:] != (512, 4):
            raise ValueError("Expected full double log-bp OHLC")
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            rows = []
            for n in (512, 256, 128, 64, 32, 16):
                v = x[:, -16:] if n == 16 else x.reshape(-1, n, 4)
                rows.append(self.interval(v).reshape(len(x), -1, 256))
        return torch.cat(rows, dim=1)[:, list(STORED)].half()


def subdivide(y, raw):
    o, h, low, c = y.unbind(-1)
    size = h - low
    r = raw[..., :1].sigmoid().squeeze(-1)
    gap, dh, dl = raw[..., 1:].tanh().unbind(-1)
    close = (low + r * size).clamp(min=low, max=h)
    op = (close + gap * size).clamp(min=low, max=h)

    def candle(a, b, hi, lo):
        return torch.stack(
            [
                a,
                torch.maximum(hi, torch.maximum(a, b)),
                torch.minimum(lo, torch.minimum(a, b)),
                b,
            ],
            -1,
        )

    first = candle(
        o, close, h + (dh * size).clamp_max(0), low + (dl * size).clamp_min(0)
    )
    second = candle(op, c, h - (dh * size).clamp_min(0), low - (dl * size).clamp_max(0))
    return torch.stack((first, second), 2).flatten(1, 2)


class FrozenPrice(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256))
        self.root = nn.Linear(256, 3)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 512))
                for _ in range(8)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(8)])
        self.out = nn.ModuleList([nn.Linear(256, 4) for _ in range(9)])

    @torch.no_grad()
    def forward(self, z):
        mem = self.input(z[:, TREE].float())
        h = mem[:, :1]
        a, b, c = self.root(h).unbind(-1)
        width = 100 * F.softplus(a)
        lo = -width * b.sigmoid()
        tree = torch.stack(
            [torch.zeros_like(lo), lo + width, lo, lo + width * c.sigmoid()], -1
        )
        for i, layer in enumerate(self.out):
            tree = subdivide(tree, layer(h))
            if i == 8:
                break
            h = (
                self.blocks[i](h).unflatten(-1, (2, 256)) + 0.5 * h[:, :, None, :]
            ).flatten(1, 2)
            if i < 4:
                k = h.size(1)
                h = h + mem[:, k - 1 : 2 * k - 1]
            if i == 4:
                h = torch.cat([h[:, :-1], h[:, -1:] + mem[:, 31:]], 1)
            h = self.norms[i](h)
        return tree


def load_frozen(directory, device):
    data = torch.load(directory / "encoder.pt", map_location="cpu", weights_only=True)
    if data["arm"] != "event":
        raise ValueError("Expected event encoder")
    encoder = FrozenEncoder()
    encoder.load_state_dict(data["state"], strict=True)
    original = FrozenPrice()
    original.load_state_dict(
        torch.load(directory / "price.pt", map_location="cpu", weights_only=True),
        strict=True,
    )
    return tuple(m.to(device).requires_grad_(False).eval() for m in (encoder, original))
