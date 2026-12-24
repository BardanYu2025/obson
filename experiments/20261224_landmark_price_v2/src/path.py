"""Two overlapping time intervals per candidate. No label or original tape in the score."""

import torch
from torch import nn


def chord(y):
    t = torch.linspace(0, 1, y.shape[1], device=y.device, dtype=y.dtype)[None, :, None]
    return y[:, :1] * (1 - t) + y[:, -1:] * t


def hats(n, dtype):
    t = torch.arange(n, dtype=dtype)[None]
    k = t[:, 1:-1].T
    return torch.minimum(t / k, (n - 1 - t) / (n - 1 - k))


def render(k, triple, n):
    # Independent direct interpolation, avoiding all unselected rows.
    t = torch.arange(n, dtype=triple.dtype)[None, :]
    s = k[:, None].to(t.dtype)
    a, b, c = [v[:, None] for v in triple.unbind(1)]
    left = a + (b - a) * (t / s)[:, :, None]
    right = b + (c - b) * ((t - s) / (n - 1 - s))[:, :, None]
    return torch.where((t <= s)[:, :, None], left, right)


def path_mean(d):
    # Exact sum of the two triangular contributions in O(n), no soft address lookup.
    n = d.shape[1]
    t = torch.arange(n, dtype=d.dtype)[None, :, None]
    left = (t * d).cumsum(1)[:, 1:-1] / t[:, 1:-1]
    right = ((n - 1 - t) * d).flip(1).cumsum(1).flip(1)[:, 1:-1] / (n - 1 - t[:, 1:-1])
    return (left + right - d[:, 1:-1]) * (2 / (n - 1))


def scale(n, dtype):
    k = torch.arange(1, n - 1, dtype=dtype)
    return (1 / 3 + (1 / k + 1 / (n - 1 - k)) / (6 * (n - 1)))[None, :, None]


def gain(q, y):
    # Reduction in total squared error / (n-1) for each *separate* pivot.
    a = chord(q)
    v = q[:, 1:-1] - a[:, 1:-1]
    return (v * (path_mean(y - a) - scale(q.shape[1], q.dtype) * v)).sum(-1)


def features(q):
    d = q - chord(q)
    rms = d.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    d = d / rms
    v = d[:, 1:-1]
    return v, torch.stack(
        [
            v * scale(q.shape[1], q.dtype),
            d.mean(1, keepdim=True).expand_as(v),
            path_mean(d),
        ],
        2,
    )


class Attention(nn.Module):
    """Content similarity to the path; the control uses permutation-invariant ranges."""

    def __init__(self, ordered):
        super().__init__()
        self.w = nn.Parameter(torch.randn(3, 4, 4) * 0.01)
        self.ordered = ordered

    def forward(self, q):
        v, keys = features(q)
        if not self.ordered:
            mid = (v.amax(1, keepdim=True) + v.amin(1, keepdim=True)) / 2
            keys = torch.stack([keys[:, :, 0], keys[:, :, 1], mid.expand_as(v)], 2)
        view = keys.flatten(2) @ self.w.flatten(0, 1)
        return (view * v).sum(-1)


def errors(q, y):
    # Mean over all fields and time positions, includes the endpoints.
    return (y - chord(q)).square().mean((1, 2))[:, None] - gain(q, y) * (
        (q.shape[1] - 1) / (4 * q.shape[1])
    )


def addresses(models, q):
    idx = {k: m(q).argmax(1) + 1 for k, m in models.items()}
    idx["M"] = torch.full_like(idx["T"], (q.shape[1] - 1) // 2)
    idx["F"] = (q - chord(q))[:, 1:-1].square().sum(2).argmax(1) + 1
    idx["G"] = gain(q, q).argmax(1) + 1
    return idx
