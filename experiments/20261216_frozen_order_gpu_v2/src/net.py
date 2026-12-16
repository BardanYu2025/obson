"""A finite causal reversible bar record and a separate contextual summary."""

import torch
from torch import nn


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


def query_scores(query, key):
    """Match the parent forward even when every parameter is frozen.

    In the parent's inference context, query.requires_grad was still True.
    Its 2D @ 3D matmul folded the batch into the time axis, then transposed
    a contiguous mm result. Freezing the query can instead select bmm.
    No reduction combines positions or different windows.
    """
    batch, steps, width = key.shape
    logits = torch.mm(key.reshape(batch * steps, width), query.t())
    return logits.view(batch, steps, query.size(0)).transpose(1, 2).contiguous()


def pool(x, seen, scores):
    weights = (
        (scores / 8**0.5).masked_fill(~seen[:, None].bool(), -torch.inf).softmax(-1)
    )
    mean = (x * seen[:, :, None]).sum(1) / seen.sum(1, keepdim=True)
    return torch.cat([mean[:, None], weights @ x], 1)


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

    def rotate_keys(self, x):
        n = x.shape[1]
        a, b = self.keys(x).reshape(len(x), n, 4, 2).unbind(3)
        c, s = self.cos[-n:], self.sin[-n:]
        return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)

    def forward(self, h, level, reference, seen, capture=False):
        x = torch.cat(
            [causal(level[:, :, None], 9), h, reference[:, :, None], seen[:, :, None]],
            -1,
        )
        x = self.embedding(x)
        x = x + self.refine(x)
        pooled = pool(x, seen, query_scores(self.query, self.rotate_keys(x)))
        if capture:
            return rounded(pooled), x, pooled
        return rounded(pooled), x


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

    def encode(self, local_prices, observed, capture=False):
        full = self.record(local_prices)
        h = rounded(full)
        # Single experimental switch. The observed quotes never come from inverse H.
        c = observed[:, :, 3]
        ref = c[:, -1:]
        d = c - ref if self.arm == "current" else c
        out = self.summary(
            h,
            torch.asinh(d),
            torch.asinh(ref / 8).expand_as(d),
            torch.ones_like(d),
            capture=capture,
        )
        return (h, *out, full) if capture else (h, *out)

    def forward(self, local_prices, observed):
        h, state, local = self.encode(local_prices, observed)
        f = self.record.inverse(h)
        return h, state, local, f, prices(f)
