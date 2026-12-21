"""One record. All learned write operations are integer translations, without wrapping."""

import torch
from torch import nn
from torch.nn import functional as F


def rnd(x):
    return x + (torch.round(x) - x).detach()


def clip(x, m=4):
    return rnd(x.clamp(-m, m) * 128) / 128


class Linear(nn.Linear):
    def forward(self, x):
        return F.linear(x, clip(self.weight, 1.5), clip(self.bias, 2))


def past(h):
    # Means exclude the observation being judged. No wraparound or future context.
    c = F.pad(h.cumsum(1), (0, 0, 1, 0))[:, :-1]
    return torch.cat(
        [
            rnd((c - F.pad(c, (0, 0, k, 0))[:, : h.shape[1]]) / k * 128) / 128
            for k in (8, 32, 128, 512)
        ],
        -1,
    )


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.event = Linear(2, 8)
        self.hist = Linear(32, 8)
        self.fuse = Linear(24, 24)
        self.f = Linear(24, 2)
        self.wick = Linear(2, 12)
        self.g = Linear(12, 2)
        for layer in (self.f, self.g):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.fast = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Linear(24, 4))
        self.difference = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Linear(24, 4))
        self.blind = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 2))
        self.score = nn.Linear(2, 1, bias=False)

    def parts(self):
        aux = [
            list(m.parameters())
            for m in (self.fast, self.difference, self.blind, self.score)
        ]
        ids = {id(p) for group in aux for p in group}
        return [[p for p in self.parameters() if id(p) not in ids], *aux]

    def features(self, a):
        return clip(F.relu(self.event(clip(a / 128))))

    def write(self, h, y):
        fused = torch.cat((h, y, clip(h * y)), -1)
        return 128 * clip(self.f(clip(F.relu(self.fuse(fused)))), 2)

    def detail(self, u):
        return 128 * clip(self.g(clip(F.relu(self.wick(clip(u / 128))))), 2)

    def forward(self, q, aux=False):
        a, b = q.chunk(2, -1)
        y = self.features(a)
        h = clip(self.hist(past(y)))
        f = self.write(h[:, 1:], y[:, 1:])
        u = b + F.pad(f, (0, 0, 0, 1))
        v = a + F.pad(self.detail(u[:, 1:]), (0, 0, 0, 1))
        z = torch.cat((v, u), -1)
        return (z, h, y) if aux else z

    def inverse(self, z):
        v, u = z.chunk(2, -1)
        a = v - F.pad(self.detail(u[:, 1:]), (0, 0, 0, 1))
        y = self.features(a)
        h = clip(self.hist(past(y)))
        b = u - F.pad(self.write(h[:, 1:], y[:, 1:]), (0, 0, 0, 1))
        return torch.cat((a, b), -1)

    def prefix(self, h, y, b):
        # Same output as two direct encodings of the shorter prefix, without the price slot.
        zero = torch.zeros_like(b[:, :1])
        return torch.cat(
            (
                self.detail(b[:, 1:]) - self.detail(zero),
                self.write(h[:, 1:], y[:, 1:])
                - self.write(
                    h[:, 1:], self.features(zero).expand(-1, h.shape[1] - 1, -1)
                ),
            ),
            -1,
        )

    def scores(self, u, h, y, on=True):
        # Real stored row vs replacing only the next event. Pair rows are consecutive.
        oi = torch.arange(len(y)) ^ 1
        c = h[:, 32:]
        x = y[:, 32:]
        real = u[:, 31:-1]
        alt = real + self.write(c, x[oi]) - self.write(c, x)
        values = torch.stack((real, alt), 0) / 128
        return self.score(values if on else values.detach()).squeeze(-1)
