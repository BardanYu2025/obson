"""One prefix state. Only artificial data in this study."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rot(x, a):
    u, v = x.chunk(2, -1)
    s, c = a.sin().to(x.dtype), a.cos().to(x.dtype)
    return torch.cat((u * c - v * s, u * s + v * c), -1)


def ff(d):
    return nn.Sequential(
        nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
    )


def masked(x, mask):
    return F.softmax(x.masked_fill(~mask, -1e30), -1) * mask


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.value = nn.Linear(d, d)
        self.pos = nn.Parameter(torch.rand(d // 2) * math.pi)
        self.price = nn.Parameter(torch.randn(d // 2) * 0.25)
        self.out = nn.Linear(d, d)
        self.ff = ff(d)

    def sv(self, x, c):
        i = torch.arange(x.shape[1], device=x.device)
        theta = (
            i[:, None] * self.pos.double() + c[..., None].double() * self.price.double()
        )
        q, k = self.qk(x).chunk(2, -1)
        return (rot(q, theta) @ rot(k, theta).transpose(-1, -2)) / math.sqrt(
            q.shape[-1]
        ), self.value(x)

    def forward(self, x, c, keep):
        if getattr(self, "point", False):
            return x + self.ff(x)
        s, v = self.sv(x, c)
        h = x + self.out(masked(s, keep) @ v)
        return h + self.ff(h)


def factors(ohlc, unit):
    # Price conversion in double precision before the first network projection.
    p = ohlc.double()
    anchor = p[:, 0, 0]
    q = (torch.log(p) - torch.log(anchor)[:, None, None]) * (10000 / unit)
    return q.float(), anchor


def mass(n):
    i = torch.arange(n)
    row = i[:, None]
    age = row - i
    common = 1 / (row + 1) + 1 / (n - i)
    return (age >= 0) * (common + 1 / (n - age)) / (3 * n)


def cost(e, radius):
    x = e.abs()
    local = x / (1 + x)
    if radius is None or radius == 1:
        return local
    middle = 0.5 + (x - 1) * 0.25
    # Tail is C1 at radius and its supremum is (1+radius)/2.
    tail = 0.25 * (1 + radius) + 0.25 * (1 + radius) * ((x - radius) / (1 + x))
    return torch.where(x <= 1, local, torch.where(x <= radius, middle, tail))


def candle(e, radius):
    mean = e.mean(-1)
    shape = torch.linalg.vector_norm(e - mean[..., None], dim=-1) * 0.5
    return cost(mean, radius) + cost(shape, None)
