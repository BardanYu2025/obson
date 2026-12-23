"""Shared price scale and two-sided attention on overlapping ordered edges."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .base import factors, rot

UNIT = 4.0
CAP = 512


class Scale(nn.Module):
    """Continuous, strictly increasing on the real line, independently learned on each side."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2) * 0.2)

    def forward(self, x):
        slope = F.softplus(self.weight)
        return x * torch.where(x < 0, slope[0], slope[1])


class Edges(nn.Module):
    def __init__(self, d=24):
        super().__init__()
        self.width = d
        self.lift = nn.Linear(4, d)
        self.qkv = nn.Linear(d, 3 * d)
        self.time = nn.Parameter(torch.rand(d // 2) * math.pi)
        self.price = nn.Parameter(torch.randn(d // 2) * 0.25)
        self.phase = nn.Parameter(torch.rand(d // 2) * math.pi)
        self.phrase = nn.Sequential(nn.Linear(3 * d, d), nn.GELU())
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.query = nn.Parameter(torch.randn(d))
        self.both = nn.Bilinear(d, d, 4)

    def units(self, x):
        o, h, low, c = x.unbind(-1)
        y = self.lift(
            torch.stack((o, c, h - torch.maximum(o, c), torch.minimum(o, c) - low), -1)
        )
        q, k, v = self.qkv(y).chunk(3, -1)

        def score(t, s):
            # Query and key rotated about relative bar and price origins.
            phase = (s - t) * self.time + (c[:, s : s + n] - c[:, t : t + n])[
                ..., None
            ] * self.price
            return (q[:, t : t + n] * rot(k[:, s : s + n], phase)).sum(-1) / math.sqrt(
                self.width
            )

        n = x.size(1) - 2
        gate = (score(2, 1) - score(2, 0) + score(1, 0) - score(1, 1)).sigmoid()[
            ..., None
        ]
        step = gate * v[:, 1:-1] + (1 - gate) * v[:, :-2]
        return self.phrase(torch.cat((y[:, 1:-1], y[:, 2:], step), -1))

    def scan(self, x, phase_on):
        edge = self.units(x)
        n = edge.size(1)
        pos = torch.arange(n)
        theta = pos[:, None] * self.phase * (1.0 if phase_on else 0.0)
        key = rot(self.key(edge), theta)
        query = rot(self.query.expand(n, -1), theta)
        score = (query @ key.transpose(-1, -2)) / math.sqrt(self.width)
        mask = pos[None, :] > pos[:, None]
        weight = score.masked_fill(mask, float("-inf")).softmax(-1)
        return weight @ self.value(edge)

    def forward(self, x, phase_on):
        n = x.size(1)
        if n < 9:
            return torch.zeros_like(x)
        # For i=4..n-5 the last admitted left edge ends at i-2,
        # and the nearest right edge starts at i+2. Context is recomputed per prefix.
        a, b = self.scan(torch.cat((x, x.flip(1)), 0), phase_on).chunk(2, 0)
        m = n - 8
        a = a[:, :m]
        b = b[:, :m].flip(1)
        # Equivalent to applying the bilinear layer independently to each position.
        w = self.both.weight
        y = (a @ w.flatten(0, 1).T).view(*a.shape[:-1], 4, self.width)
        value = (y * b[..., None, :]).sum(-1) + self.both.bias
        return F.pad(value, (0, 0, 4, 4))


class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode_price = Scale()
        self.decode_price = Scale()
        self.trunk = Edges()

    def forward(self, p, mode):
        if not 1 <= p.size(1) <= CAP or mode not in ("address", "content", "plain"):
            raise ValueError("outside protocol")
        q, a = factors(p, UNIT)
        u = self.encode_price(q)
        v = self.trunk(u, mode == "address")
        row = torch.stack((u, v), -1)
        row[:, 0, 0, 0] = a
        row[:, 0, 0, 1] = 0
        return F.pad(row.flip(1), (0, 0, 0, 0, 0, CAP - p.size(1))).flatten(1)

    def read(self, z):
        if z.ndim != 2 or z.size(1) != CAP * 8 or not torch.isfinite(z).all():
            raise ValueError("bad row")
        v = z.reshape(-1, CAP, 4, 2)
        i = torch.arange(CAP)
        last = torch.where((v != 0).any((-1, -2)), i, -1).amax(1)
        idx = torch.arange(len(z))
        anchor = v[idx, last, 0, 0]
        if (last < 0).any() or (anchor <= 0).any() or (v[idx, last, 0, 1] != 0).any():
            raise ValueError("bad anchor")
        at = last[:, None] - i
        active = at >= 0
        price = v[idx[:, None], at.clamp_min(0)]
        price = torch.where(active[..., None, None], price, 0.0)
        price[:, 0, 0, 0] = 0
        full, blind = self.decode_price(price).unbind(-1)
        return last + 1, anchor, full, blind
