"""A local neural writer and a blind writer. The sole decoder adds two readings."""

import torch
from torch import nn
from .base import Attention, ff, masked, factors

UNIT = 4.0  # one relative unit corresponds to 4 log bp
CAP = 512


class Outside(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lift = nn.Linear(4, d)
        self.pre = ff(d)
        self.trunk = Attention(d)
        self.path = Attention(d)
        self.combine = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 4))

    def scan(self, q):
        # Causal, oriented inward from the beginning of each side of the history.
        o, h, low, c = q.unbind(-1)
        x = torch.stack((o, c, h - torch.maximum(o, c), torch.minimum(o, c) - low), -1)
        i = torch.arange(q.size(1))
        lag = i[:, None] - i[None, :]
        x = self.lift(x)
        x = self.trunk(x + self.pre(x), c, lag >= 0)
        s, v = self.path.sv(x, c)
        # Two-edge detour (t,k,0) compared with (t,0) and (k,k).
        logits = (
            s - s[:, :, :1] + (s[:, :, 0] - s.diagonal(dim1=-2, dim2=-1))[:, None, :]
        )
        att = masked(logits, (lag > 0) & (i[None, :] > 0))
        x = x + self.path.out(att @ v)
        return x + self.path.ff(x)

    def forward(self, q):
        n = q.size(1)
        if n < 5:
            return torch.zeros_like(q)
        a, b = self.scan(torch.cat((q, q.flip(1)), 0)).chunk(2, 0)
        # At i use only [0,i-2] and [i+2,n-1]. No teacher-forced target.
        left, right = a[:, : n - 4], b.flip(1)[:, 4:]
        m = self.combine(torch.cat((left, right), -1))
        return torch.nn.functional.pad(m, (0, 0, 2, 2))


class Writer(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.outside = Outside(d)
        self.up = nn.Linear(2, d)
        self.revise = ff(d)
        self.out = nn.Linear(d, 1)

    def forward(self, bars, mode):
        q, anchor = factors(bars, UNIT)
        n = bars.size(1)
        if not 1 <= n <= CAP or mode not in ("full", "joint", "separate"):
            raise ValueError("outside protocol")
        m = self.outside(q)
        # 'separate' is a deliberately canceling diagnostic. Full and joint learn the correction.
        context = m if mode != "separate" else m * 0
        f = self.up(torch.stack((q, context), -1))
        r = self.out(f + self.revise(f)).squeeze(-1)
        if mode == "separate":
            r = r - m
        pair = torch.stack((m, r), -1)
        # Oldest open is the price anchor. Its relative quote is identically 0.
        # This slot is always nonzero and determines the end of valid support.
        pair = pair.clone()
        pair[:, 0, 0, 0] = anchor.to(q)
        pair[:, 0, 0, 1] = 0
        row = torch.nn.functional.pad(pair.flip(1), (0, 0, 0, 0, 0, CAP - n))
        return row.flatten(1)


def read(z):
    if z.ndim != 2 or z.size(1) != CAP * 8 or not torch.isfinite(z).all():
        raise ValueError("bad row")
    v = z.view(-1, CAP, 4, 2)
    i = torch.arange(CAP)
    j = torch.where((v != 0).any((-1, -2)), i, -1).amax(1)
    b = torch.arange(len(z))
    a = v[b, j, 0, 0]
    if (j < 0).any() or (a <= 0).any() or (v[b, j, 0, 1] != 0).any():
        raise ValueError("bad anchor")
    at = j[:, None] - i
    t = v[b[:, None], at.clamp_min(0)]
    t = torch.where((at >= 0)[..., None, None], t, 0.0)
    t = t.clone()
    t[:, 0, 0, 0] = 0
    blind, detail = t.unbind(-1)
    return j + 1, a, blind + detail, blind, detail
