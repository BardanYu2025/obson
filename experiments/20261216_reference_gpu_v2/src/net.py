"""A finite causal reversible bar record and a separate contextual summary."""

import torch
from torch import nn
from torch.nn import functional as F


def prices(x):
    g, b, u, d = x.unbind(-1)
    g = torch.cat((torch.zeros_like(g[:, :1]), g[:, 1:]), dim=1)
    # Parallel prefix with a fixed addition order, including backward on CUDA.
    c = g + b
    step = 1
    while step < c.shape[1]:
        c = torch.cat([c[:, :step], c[:, step:] + c[:, :-step]], 1)
        step *= 2
    o = c - b
    return torch.stack(
        [
            o,
            torch.maximum(o, c) + u.clamp_min(0),
            torch.minimum(o, c) - d.clamp_min(0),
            c,
        ],
        -1,
    )


def rounded(x):
    # Use FP16 round-trip values with the native cast backward.
    return x.half().float()


def causal(x, n):
    # No future or right-side padding. Avoid overlapping unfold backward on CUDA.
    size = x.shape[1]
    left = torch.cat([x.new_zeros(len(x), n - 1, x.size(2)), x], dim=1)
    return torch.stack([left[:, j : j + size, :] for j in range(n)], -1).flatten(2)


class Record(nn.Module):
    def __init__(self):
        super().__init__()

        def side():
            return nn.Sequential(
                nn.Linear(6, 12, bias=False),
                nn.SiLU(),
                nn.Linear(12, 2, bias=False),
                nn.Tanh(),
            )

        self.f, self.g = side(), side()

    def forward(self, x):
        a, b = x.chunk(2, -1)
        p = a + 0.25 * self.f(causal(b, 3))
        q = b + 0.25 * self.g(causal(p, 3))
        return torch.cat([p, q], -1)

    def inverse(self, h):
        p, q = h.chunk(2, -1)
        b = q - 0.25 * self.g(causal(p, 3))
        a = p - 0.25 * self.f(causal(b, 3))
        return torch.cat([a, b], -1)


class Summary(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.refine = nn.Sequential(nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 32))
        self.keys = nn.Linear(32, 8)
        self.query = nn.Parameter(torch.randn(7, 8) * 0.25)
        angles = torch.outer(
            torch.arange(-511, 1), 10000.0 ** (-torch.arange(0, 8, 2) / 8)
        )
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    def forward(self, h, level, reference, seen):
        n = level.shape[1]
        x = torch.cat(
            [causal(level[:, :, None], 9), h, reference[:, :, None], seen[:, :, None]],
            -1,
        )
        x = self.embedding(x)
        x = x + self.refine(x)
        a, b = self.keys(x).reshape(len(x), n, 4, 2).unbind(3)
        c, s = self.cos[-n:], self.sin[-n:]
        key = torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
        weights = (
            (self.query @ key.transpose(1, 2) / 8**0.5)
            .masked_fill(~seen[:, None].bool(), -torch.inf)
            .softmax(-1)
        )
        mean = (x * seen[:, :, None]).sum(1) / seen.sum(1, keepdim=True)
        return rounded(torch.cat([mean[:, None], weights @ x], 1)), x


class Memory(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ("current", "first"):
            raise ValueError(arm)
        self.arm = arm
        self.record = Record()
        self.summary = Summary()
        self.events = nn.Linear(32, 8)
        self.process = nn.Linear(256, 14)
        self.delta_s = nn.Linear(256, 8, bias=False)
        self.delta_h = nn.Linear(4, 4, bias=False)
        self.coarse = nn.Linear(256, 16)

    def encode(self, local_prices, observed):
        h = rounded(self.record(local_prices))
        # Single experimental switch. The observed quotes never come from inverse H.
        c = observed[:, :, 3]
        ref = c[:, -1:]
        d = c - ref if self.arm == "current" else c
        state, local = self.summary(
            h, torch.asinh(d), torch.asinh(ref / 8).expand_as(d), torch.ones_like(d)
        )
        return h, state, local

    def forward(self, local_prices, observed):
        h, state, local = self.encode(local_prices, observed)
        f = self.record.inverse(h)
        return h, state, local, f, prices(f)

    def cards(self, segments, phase):
        # Both views are independently centered using only their own visible bars.
        x = segments.reshape(-1, 64)
        a = (torch.arange(64, device=x.device) - phase) % 4 < 2
        mask = torch.stack([a, ~a], 0).float()[:, None].expand(-1, len(x), -1)
        value = x[None] * mask
        centered = (value - value.sum(-1, keepdim=True) / 32) * mask
        layer = centered / (centered.square().sum(-1, keepdim=True) / 32 + 1e-5).sqrt()
        d = layer.reshape(-1, 64).float()
        s, _ = self.summary(
            d.new_zeros(*d.shape, 4), d, torch.zeros_like(d), mask.reshape_as(d)
        )
        return F.normalize(s.flatten(1), dim=1).view(2, -1, 2, 256)
