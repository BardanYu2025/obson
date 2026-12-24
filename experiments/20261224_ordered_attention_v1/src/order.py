"""Exact expectation of sorted attention samples. No sampling at run time."""

from functools import lru_cache
import math
import torch
from torch import nn
from .identity import CFG

K = CFG["order"]


def masses(w, k):
    # For slot r, P(T_(r) <= i) = P(Bin(k, F_i) >= r).
    f = w.double().cumsum(1)
    f = f / f[:, -1:]

    # 0**0 has bad derivatives on some backends. Generate by multiplication.
    def powers(x):
        a = [torch.ones_like(x)]
        for _ in range(k):
            a.append(a[-1] * x)
        return a

    a, b = powers(f), powers(1 - f)
    terms = torch.stack(
        [math.comb(k, r) * a[r] * b[k - r] for r in range(k, 0, -1)], -1
    )
    cdf = terms.cumsum(2).flip(2)
    return cdf.diff(dim=1, prepend=torch.zeros_like(cdf[:, :1])).to(w.dtype)


@lru_cache(maxsize=8)
def fixed(n, dtype):
    return masses(torch.ones(1, n, dtype=dtype), K)


def pool(w, value, ordered):
    if ordered:
        att = masses(w, K)
    else:
        att = w.unsqueeze(2) * fixed(w.size(1), w.dtype)
        att = att / att.sum(1, keepdim=True)
    return (value.unsqueeze(2) * att).sum(1)


class Writer(nn.Module):
    def __init__(self, ordered):
        super().__init__()
        self.ordered = ordered
        self.score = nn.Sequential(
            nn.Linear(1, 8), nn.SiLU(), nn.Linear(8, 1, bias=False)
        )
        self.register_buffer("ij", torch.triu_indices(K, K))
        self.mix = nn.Parameter(torch.randn(self.ij.shape[1]) / K)

    def forward(self, c):
        r = c / (c.square().mean(1, keepdim=True) + 1e-6).sqrt()
        w = self.score(r.abs().unsqueeze(2)).squeeze(2).softmax(1)
        s = pool(w, r.tanh(), self.ordered)
        i, j = self.ij
        h = ((s[:, i] * s[:, j]) * self.mix).sum(1)
        return torch.cat([s, h[:, None]], 1)


def paired_loss(h):
    a, b = h.chunk(2)
    a, b = a - a.mean(), b - b.mean()
    return (
        -(a * b).mean()
        / ((a.square().mean() + 1e-6) * (b.square().mean() + 1e-6)).sqrt()
    )


def scan(c):
    # Maximize the signed sum over all weak cuts for each possible start direction.
    outcomes = []
    for a, b in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        prefix = nn.functional.pad(c.cumsum(1), (1, 0))
        best = a * prefix
        for sign in (-a, b, -b):
            s = sign * prefix
            best = s + (best - s).cummax(1).values
        outcomes.append(best[:, -1])
    aa, ab, ba, bb = outcomes
    return torch.maximum(aa, bb) - torch.maximum(ab, ba)
