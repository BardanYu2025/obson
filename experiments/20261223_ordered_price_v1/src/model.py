"""Ordered versus exchangeable content retrieval and a two-number price code."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .base import factors, rot

UNIT = 4.0
CAP = 512


class Edges(nn.Module):
    def __init__(self, d):
        super().__init__()
        assert d > 0 and d % 2 == 0
        self.width = d
        self.lift = nn.Linear(4, d)
        self.qkv = nn.Linear(d, 3 * d)
        self.time = nn.Parameter(torch.rand(d // 2) * math.pi)
        self.price = nn.Parameter(torch.randn(d // 2) * 0.25)
        self.phrase = nn.Sequential(nn.Linear(3 * d, d), nn.GELU())
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, 4)
        self.query = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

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

    def forward(self, x, arm):
        # For position i=4+j, read triples ending at 2..i-2,
        # queried by the reversed triple (i+4,i+3,i+2).
        n = x.size(1)
        m = n - 8
        assert m > 0
        left, right = self.units(torch.cat((x, x.flip(1)), 0)).chunk(2, 0)
        left = left[:, :m]
        right = right[:, :m].flip(1)
        q = self.query(self.norm(right))
        k = self.key(self.norm(left))
        logits = (q @ k.transpose(1, 2)) / math.sqrt(self.width)
        return weights(logits, arm) @ self.value(left)


def weights(logits, arm):
    # Index 0 is the oldest. Include a zero-valued fallback in BOTH modes.
    s = logits.masked_fill(
        torch.ones_like(logits, dtype=torch.bool).triu(1), float("-inf")
    )
    if arm == "bag":
        return F.pad(s, (1, 0)).softmax(-1)[..., 1:]
    if arm != "order":
        raise ValueError(arm)
    # Exclusive suffix product in log space. No subtraction of nearly equal prefix sums.
    tail = F.pad((-F.softplus(s[..., 1:])).flip(-1).cumsum(-1).flip(-1), (0, 1))
    return s.sigmoid() * tail.exp()


def encode(net, p, arm):
    # The input contract here is positive FP32 quotes. No tick or fitted scale.
    if p.dtype != torch.float32 or not 1 <= p.size(1) <= CAP or p.size(-1) != 4:
        raise ValueError("outside contract")
    if not (torch.isfinite(p) & (p > 0)).all():
        raise ValueError("nonpositive or nonfinite price")
    x, a = factors(p, UNIT)
    n = p.size(1)
    a = a.float()
    middle = a[:, None, None].expand_as(p).clone()
    if n >= 9:
        # Fixed local baseline, identical in both arms. No query-specific metadata.
        ref = (p[:, 2 : n - 6, 3].double() + p[:, 6 : n - 2, 3].double()) * 0.5
        adj = net(x, arm)
        middle[:, 4:-4] = (
            ref[..., None] + (a[:, None, None].double() * UNIT / 10000) * adj.double()
        ).float()
    # Check an exact-subtraction sufficient condition, do not repair samples.
    if not ((middle >= p * 0.5) & (middle <= p * 2)).all():
        raise ValueError("outside factor-two precision safeguard")
    correction = p - middle
    pair = torch.stack((middle, correction), dim=-1)
    return F.pad(pair.flip(1), (0, 0, 0, 0, 0, CAP - n)).flatten(1)


def read(z, fraction=1.0):
    # No bars, length, network or external anchor here.
    if z.ndim != 2 or z.size(-1) != CAP * 8 or not torch.isfinite(z).all():
        raise ValueError("invalid record")
    pair = z.view(-1, CAP, 4, 2)
    real = (pair[..., 0] > 0).all(-1)
    length = real.sum(1)
    i = torch.arange(CAP)
    valid = i < length[:, None]
    if not torch.equal(valid, real) or (length == 0).any() or (pair[~valid] != 0).any():
        raise ValueError("noncontiguous input")
    idx = (length[:, None] - 1 - i).clamp_min(0)
    stored = pair[torch.arange(len(z))[:, None], idx]
    out = stored[..., 0] + fraction * stored[..., 1]
    return length, torch.where(valid[..., None], out, 0.0)


def distortion(z):
    # Integral of normalized squared price distortion over all read fractions [0,1].
    # z is written by encode. Raw opening anchor is the oldest valid first coordinate.
    pair = z.view(-1, CAP, 4, 2)
    n = (pair[:, :, 0, 0] > 0).sum(1)
    a = pair[torch.arange(len(z)), n - 1, 0, 0]
    d = pair[..., 1].flip(1)
    d = d[
        torch.arange(len(z))[:, None],
        (CAP - n[:, None] + torch.arange(CAP)).clamp_max(CAP - 1),
    ]
    e = (d / (a[:, None, None] * UNIT / 10000)).square() / 3
    return torch.where((torch.arange(CAP) < n[:, None])[..., None], e, 0)
