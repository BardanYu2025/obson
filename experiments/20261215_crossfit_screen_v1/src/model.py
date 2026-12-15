"""The decoder and all questions see only the returned state."""

import torch
from torch import nn
from torch.nn import functional as F
from .candles import C


def pack(u):
    digits = ((1 + u) * 1.5).round().to(torch.long)
    return (digits << torch.arange(0, 8, 2)).sum(-1).byte()


def unpack(bits):
    digits = (bits.long().unsqueeze(-1) >> torch.arange(0, 8, 2)) & 3
    return digits.float() * (2 / 3) - 1


def store(u, kind):
    if kind == "float":
        return u
    if kind != "byte":
        raise ValueError(kind)
    hard = unpack(pack(u))
    return hard + (u - u.detach())


def read(z, starts, n):
    if n < 8 or starts.min() < 0 or starts.max() + n > z.shape[1]:
        raise ValueError("address")
    borders = torch.arange(9) * n // 8
    ix = starts.unsqueeze(-1) + borders
    prefix = F.pad(z.double().cumsum(1), (0, 0, 1, 0))
    points = prefix[torch.arange(len(z))[:, None, None], ix]
    return (points.diff(dim=2) / borders.diff()[:, None]).flatten(2).to(z.dtype)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.h = heads
        d = width // heads
        freqs = 10000.0 ** (-torch.arange(0, d, 2) / d)
        angles = torch.outer(torch.arange(512), freqs)
        self.register_buffer("sine", angles.sin())
        self.register_buffer("cosine", angles.cos())
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 3 * width),
            nn.SiLU(),
            nn.Linear(3 * width, width),
        )

    def rotate(self, x):
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack(
            [a * self.cosine - b * self.sine, b * self.cosine + a * self.sine], -1
        ).flatten(-2)

    def forward(self, x):
        q, k, v = self.qkv(x).view(len(x), 512, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v)
        x = x + self.out(h.transpose(1, 2).flatten(2))
        return x + self.ff(x)


class Writer(nn.Module):
    def __init__(self, w, local, h, d):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(5, local), nn.SiLU(), nn.Linear(local, w))
        self.conv = nn.Conv1d(w, w, 5, padding=2)
        self.deep = nn.Sequential(
            *(Attention(w, h) for _ in range(d)),
            nn.LayerNorm(w),
            nn.Linear(w, 4),
            nn.Tanh(),
        )

    def forward(self, x, scale):
        h = self.embed(torch.cat([x[:, :, :4] / scale, x[:, :, 4:]], -1))
        return self.deep(h + F.silu(self.conv(h.transpose(1, 2))).transpose(1, 2))


class Price(nn.Module):
    def __init__(self, local):
        super().__init__()
        self.pre = nn.Linear(4, local)
        self.layers = nn.ModuleList(
            nn.Conv1d(local, local, 3, padding=d, dilation=d) for d in (1, 2, 4, 8)
        )
        self.out = nn.Linear(local, 4)

    def forward(self, z, level):
        h = self.pre(z).transpose(1, 2)
        for conv in self.layers:
            h = h + F.silu(conv(h))
        c, b, up, dn = self.out(h.transpose(1, 2)).unbind(-1)
        c = c * level
        o = c - b
        return torch.stack(
            [
                o,
                torch.maximum(o, c) + F.softplus(up),
                torch.minimum(o, c) - F.softplus(dn),
                c,
            ],
            -1,
        )


class Codec(nn.Module):
    def __init__(
        self, w=C["width"], local=C["local_width"], h=C["heads"], d=C["layers"]
    ):
        super().__init__()
        self.writer = Writer(w, local, h, d)
        self.price = Price(local)
        self.delta = nn.Conv1d(4, 4, 3, padding=1, bias=False)
        self.card = nn.Sequential(nn.Linear(4, local), nn.SiLU(), nn.Linear(local, 32))
        self.position = nn.Parameter(torch.randn(1, 32, 32) * 0.25)
        self.key = nn.Linear(32, 32, bias=False)

    def margin(self, z, batch):
        x = batch["card"]
        pos = F.interpolate(
            self.position, size=x.shape[2], mode="linear", align_corners=False
        )
        k = self.key((self.card(x) * pos.transpose(1, 2)).mean(2))
        q = read(z, batch["pair"], batch["n"])

        def diff(v):
            a, b = F.normalize(v, dim=-1, eps=0.001).unbind(1)
            return a - b

        return (diff(q) * diff(k)).sum(-1)
