"""Same price in the same prefix: does it need a different coding function?"""

import torch
from torch import nn
from torch.nn import functional as F
from .net import Encoder, ff


class QuoteEncoder(Encoder):
    def __init__(self, n, d, arm):
        super().__init__(n, d, 8)
        del self.write, self.freq
        self.arm = arm
        self.begin = nn.Linear(1, d)
        self.condition = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.condition.weight)
        self.nonlinear = ff(d)
        self.finish = nn.Linear(d, 2)

    def forward(self, x, anchor, start=0):
        b, m, _ = x.shape
        assert 0 <= start < m <= len(self.i)
        row = self.i[start:m]
        age = row[:, None] - self.i
        present = age >= 0
        loc = age.clamp_min(0)
        # x contains the four observed relative quote values in O,H,L,C order.
        token = self.begin(x[:, loc, ..., None])
        if self.arm != "Q":
            o, h, lw, c = x.unbind(-1)
            path_input = torch.stack(
                (o, c, h - torch.maximum(o, c), torch.minimum(o, c) - lw), -1
            )
            hist, lag = self.history(path_input, start)
            ctx = self.condition(hist)
            if self.arm == "G":
                ctx = (ctx * (lag >= 0)[..., None]).sum(2, keepdim=True) / (row + 1)[
                    None, :, None, None
                ]
            elif self.arm == "L":
                ctx = ctx[:, self.i[: len(row), None], loc]
            else:
                raise ValueError(self.arm)
            token = token + ctx[:, :, :, None, :]
        v = self.finish(token + self.nonlinear(token)) * present[None, :, :, None, None]
        a, d = v.unbind(-1)
        # Remove one DC coordinate, retaining equality of identical pairs.
        d = 1.0 + (d - d.mean((-1, -2), keepdim=True))
        z = F.normalize(torch.stack((a, d), -1).flatten(-3), dim=-1)
        return z * anchor.float()[:, None, None]


class QuoteDecoder(nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.register_buffer("age", torch.arange(n))
        self.begin = nn.Linear(2, d)
        self.nonlinear = ff(d)
        self.finish = nn.Linear(d, 1)
        self.summary = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, z, backup=False):
        v = z.reshape(len(z), len(self.age), 4, 2)
        v = v / v[..., 1].mean((1, 2))[:, None, None, None]
        score = self.summary(v.flatten(-2)).squeeze(-1).cumsum(1)
        ok = self.age <= score.argmax(1, keepdim=True)
        h = self.begin(v)
        quote = self.finish(h + self.nonlinear(h)).squeeze(-1)
        # The score never changes these per-price estimates.
        return score, ok, quote, quote if backup else quote[:0]


class QuoteNet(nn.Module):
    def __init__(self, n, d, arm):
        super().__init__()
        self.n = n
        self.encoder = QuoteEncoder(n, d, arm)
        self.decoder = QuoteDecoder(n, d)
