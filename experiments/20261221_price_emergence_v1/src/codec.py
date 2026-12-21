"""Finite reversible additive coupling. Every deployed forward tensor is dyadic."""

import torch
from torch import nn
from torch.nn import functional as F


def rounding(x):
    return x + (torch.round(x) - x).detach()


def lattice(x, magnitude, unit):
    return rounding(x.clamp(-magnitude, magnitude) * unit) / unit


class Dyadic(nn.Linear):
    def forward(self, x):
        # Float32 exact on the discrete forward pass: integer accumulator < 2**24.
        return F.linear(x, lattice(self.weight, 1.5, 256), lattice(self.bias, 2, 256))


def box(x, width):
    # Zero padding, no wraparound in time. A power of two is exactly representable.
    acc = F.pad(torch.cumsum(x, 1), (0, 0, width // 2 + 1, 0))
    # Right padding of the prefix must repeat the endpoint.
    acc = torch.cat([acc, acc[:, -1:].expand(-1, width // 2 - 1, -1)], 1)
    return (acc[:, width:] - acc[:, :-width]) / width


def flanks(h):
    # At i use [i-w,i) and (i,i+w]. Prefix is exact on the lattice.
    s = F.pad(h.cumsum(1), (0, 0, 1, 0))
    views = []
    for w in (8, 32, 128):
        left = (s[:, :-1] - F.pad(s[:, : -1 - w], (0, 0, w, 0))) / w
        end = torch.cat([s[:, w + 1 :], s[:, -1:].expand(-1, w, -1)], 1)
        right = (end - s[:, 1:]) / w
        views.extend([rounding(t * 128) / 128 for t in [left, right]])
    return views


class Shift(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = Dyadic(2, 8)
        self.fuse = Dyadic(56, 32)
        self.write = Dyadic(32, 2)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.write.bias)

    def forward(self, x):
        h = lattice(F.relu(self.embed(x / 128)), 4, 128)
        views = [h] + flanks(h)
        v = lattice(F.relu(self.fuse(torch.cat(views, -1))), 4, 128)
        return rounding(self.write(v).clamp(-4, 4) * 128)


def circle(x):
    return x - 4096 * ((x + 2048) / 4096).floor().detach()


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = Shift()
        self.g = Shift()
        self.fast = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 4))
        self.diff = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 8))
        self.blanks = nn.ModuleList([nn.Linear(4, 3) for _ in range(5)])
        self.register_buffer("ramp", torch.arange(512).view(1, 512, 1) / 512)

    def forward(self, x):
        a, b = x.chunk(2, -1)
        u = circle(b + self.f(a))
        v = circle(a + self.g(u))
        return torch.cat([v, u], -1).flatten(1)

    def recover(self, z):
        v, u = z.reshape(-1, 512, 4).chunk(2, -1)
        a = circle(v - self.g(u))
        b = circle(u - self.f(a))
        return torch.cat([a, b], -1)

    def simple(self, z):
        h = z.reshape(-1, 512, 4) / 160
        return self.fast(torch.cat([h, box(h, 16)], -1))

    def edge(self, dz):
        d = dz.reshape(-1, 512, 4) / 160
        return self.diff(
            torch.cat([((self.ramp - 1) * d).sum(1), (self.ramp * d).sum(1)], 1)
        )

    def distribution(self, z, width):
        a = z.reshape(len(z), 512 // width, width, 4).mean(2) / 160
        center, left, right = self.blanks[(1, 4, 8, 16, 32).index(width)](a).unbind(-1)
        return torch.stack(
            [center - F.softplus(left), center, center + F.softplus(right)], -1
        )


def contrast(x, y):
    logits = (F.normalize(x) @ F.normalize(y).T) / 0.10
    label = torch.arange(len(x), device=x.device)
    return (F.cross_entropy(logits, label) + F.cross_entropy(logits.T, label)) * 0.5
