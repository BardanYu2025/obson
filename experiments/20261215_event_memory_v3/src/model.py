"""One encoder for every interval. Every readout sees only stored coordinates."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import DESIGN as D
from .events import HEAD
from .geometry import LEVELS, RESTORE, STORE, normalized, root_prices, segments, split


def rotary(x, positions):
    theta = positions.float()[:, None] * torch.exp(
        -math.log(10000) * torch.arange(0, 64, 2, device=x.device) / 64
    )
    a, b = x[..., ::2], x[..., 1::2]
    co, si = theta.cos().to(x.dtype), theta.sin().to(x.dtype)
    return torch.stack((a * co - b * si, b * co + a * si), -1).flatten(-2)


class FF(nn.Module):
    def __init__(self, d=256, inner=768):
        super().__init__()
        self.up = nn.Linear(d, inner * 2, bias=False)
        self.down = nn.Linear(inner, d, bias=False)

    def forward(self, x):
        g, v = self.up(x).chunk(2, -1)
        return self.down(F.silu(g) * v).float()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(256)
        self.qkv = nn.Linear(256, 768, bias=False)
        self.proj = nn.Linear(256, 256, bias=False)
        self.post = nn.RMSNorm(256)
        self.ff = FF()

    def forward(self, x, pos):
        q, k, v = (
            self.qkv(self.norm(x))
            .unflatten(-1, (3, 4, 64))
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(
            rotary(q, pos), rotary(k, pos), v, is_causal=True
        )
        x = x + 0.25 * self.proj(y.transpose(1, 2).flatten(-2)).float()
        return x + 0.25 * self.ff(self.post(x))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(6, 256)
        self.stem = nn.Sequential(nn.Linear(6, 128), nn.SiLU(), nn.Linear(128, 256))
        self.local = nn.ModuleList(
            nn.Conv1d(256, 256, 2, dilation=d) for d in (1, 2, 4)
        )
        self.blocks = nn.ModuleList(Block() for _ in range(D["layers"]))
        self.norm = nn.RMSNorm(256)

    def forward(self, x):
        local = self.linear(x).float() + self.stem(x).float()
        v = local
        for i, conv in enumerate(self.local):
            v = (
                v
                + F.silu(
                    conv(F.pad(v.transpose(1, 2), (2**i, 0))).transpose(1, 2)
                ).float()
            )
        pos = torch.arange(len(x[0]), device=x.device)
        for block in self.blocks:
            v = block(v, pos)
        return self.norm(v + local)


def order_pool(p):
    """[B,T,K,3] -> [B,K,6]. Strictly separate bar indices. O(T) work."""
    if p.size(1) < 3:
        raise ValueError("Three distinct bars required")
    a, b, c = p.float().permute(3, 0, 2, 1).contiguous().unbind(0)
    before = a.cummax(-1).values[..., :-1]
    after = c.flip(-1).cummax(-1).values.flip(-1)[..., 1:]
    ab = torch.minimum(before, b[..., 1:]).amax(-1)
    bc = torch.minimum(b[..., :-1], after).amax(-1)
    abc = torch.minimum(
        torch.minimum(before[..., :-1], after[..., 1:]), b[..., 1:-1]
    ).amax(-1)
    return torch.stack((a.amax(-1), b.amax(-1), c.amax(-1), ab, bc, abc), -1)


def mix_pool(scores, values, ordered, reverse=False):
    """Content readout for dense gradients; add parameter-free ordered evidence in one arm."""
    weights = (0.8 * scores.float().softmax(1) + 0.2 / scores.size(1)).unsqueeze(-1)
    dense = (weights * values.float().unflatten(-1, (3, 2))).sum(1).flatten(-2)
    if not ordered:
        return dense
    evidence = order_pool((scores.flip(1) if reverse else scores).float().sigmoid())
    return dense + (evidence - 0.5)


def unit_shape(x):
    return F.normalize(x[..., :192].float(), dim=-1)


class Encoder(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in D["arms"]:
            raise ValueError(arm)
        self.arm = arm
        self.trunk = Backbone()
        self.scores = nn.Linear(256, 96)
        self.values = nn.Linear(256, 192)
        self.energy = nn.Sequential(nn.Linear(257, 128), nn.SiLU(), nn.Linear(128, 64))
        self.read = nn.Sequential(
            nn.LayerNorm(192),
            nn.Linear(192, 192),
            nn.LayerNorm(192, elementwise_affine=False),
        )
        self.inspect = False
        self.reverse = False
        self.ordered = True
        self.records = []

    def interval(self, x):
        v, width = normalized(x)
        h = self.trunk(v.float())
        logits = self.scores(h).unflatten(-1, (32, 3))
        values = self.values(h).unflatten(-1, (32, 6))
        if self.inspect and logits.requires_grad:
            logits.retain_grad()
            self.records.append(logits)
        u = mix_pool(logits, values, self.ordered, self.reverse).flatten(1)
        shape = self.read(u).float()
        scale = self.energy(
            torch.cat([h.mean(1), width.float().log1p()[:, None]], 1)
        ).float()
        return torch.cat([shape, scale], 1).half().float()

    def forward(self, x):
        if x.shape[1:] != (512, 4):
            raise ValueError("Only 512-bar windows")
        result = [
            self.interval(segments(x, n)).reshape(len(x), -1, 256) for n in LEVELS
        ]
        return torch.cat(result, 1)[:, STORE]


class PriceDecoder(nn.Module):
    """Coarse-to-fine. Shared weights, with either a single 512-bar row or the full tree."""

    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256))
        self.root = nn.Linear(256, 3)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 512))
            for _ in range(8)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(256) for _ in range(8))
        self.out = nn.ModuleList(nn.Linear(256, 4) for _ in range(9))
        for layer in self.out:
            nn.init.normal_(layer.weight, std=0.006)
            nn.init.zeros_(layer.bias)

    def forward(self, z, root_only=False):
        if root_only:
            if z.shape[1:] == (32, 256):
                z = z[:, -1]
            if z.shape[1:] != (256,):
                raise ValueError("Need the 512-bar row")
            mem = self.input(z.contiguous()[:, None]).float()
        else:
            if z.shape[1:] != (32, 256):
                raise ValueError("Need complete memory")
            mem = self.input(z[:, RESTORE]).float()
        h = mem[:, :1]
        y = root_prices(self.root(h).float())
        levels = [y]
        ratios = []
        for k in range(9):
            raw = self.out[k](h).float()
            r = torch.cat([raw[..., :1].sigmoid(), raw[..., 1:].tanh()], -1)
            y = split(y, r)
            ratios.append(r)
            levels.append(y)
            if k == 8:
                break
            h = (
                self.blocks[k](h).float().unflatten(-1, (2, 256))
                + 0.5 * h[:, :, None, :]
            ).flatten(1, 2)
            if not root_only:
                if k < 4:
                    left = 2 ** (k + 1) - 1
                    h = h + mem[:, left : left + 2 ** (k + 1)]
                elif k == 4:
                    h = torch.cat([h[:, :-1], h[:, -1:] + mem[:, 31:]], 1)
            h = self.norms[k](h)
        o, high, low, c = y.unbind(-1)
        fields = torch.stack(
            [c, c - o, high - torch.maximum(o, c), torch.minimum(o, c) - low], -1
        )
        return fields, levels, ratios


class Network(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.encoder = Encoder(arm)
        self.decoder = PriceDecoder()
        self.shape = nn.Linear(192, 104)
        self.intensity = nn.Linear(64, 3)
        # Last constructor: the process head cannot change shared initialization.
        self.events = nn.Linear(192, 2 * sum(HEAD)) if arm == "event" else None

    def direct(self, z):
        return self.shape(z[..., :192]).float(), self.intensity(z[..., 192:]).float()
