"""An invertible coordinate update with a bounded spectral norm, no second record."""

import torch
from torch import nn
from torch.nn import functional as F
from .identity import CFG


def limit(w):
    t = w if w.size(0) <= w.size(1) else w.T
    bound = (t @ t.T).abs().sum(-1).amax().clamp_min(1).sqrt()
    return w / bound


class Shear(nn.Module):
    def __init__(self, n, k):
        super().__init__()
        self.q = nn.Linear(n, k, bias=False)
        self.v = nn.Linear(k, n, bias=False)

    def forward(self, x):
        return F.linear(F.relu(F.linear(x, limit(self.q.weight))), limit(self.v.weight))


class Map(nn.Module):
    def __init__(self, n=CFG["content"] // 2, k=CFG["projection_hidden"]):
        super().__init__()
        self.f, self.g = Shear(n, k), Shear(n, k)

    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        u = a + self.f(b)
        return torch.cat([u, b + self.g(u)], -1)

    def inverse(self, z):
        u, v = z.chunk(2, dim=-1)
        b = v - self.g(u)
        return torch.cat([u - self.f(b), b], -1)
