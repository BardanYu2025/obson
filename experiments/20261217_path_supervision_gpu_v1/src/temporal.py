"""A final temporal shear. Only unchanged coordinates are used as conditions."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def frequency(position):
    t = position[:, None] * 10000.0 ** (-torch.arange(0, 8, 2, dtype=torch.float64) / 8)
    return torch.stack((t.cos(), t.sin()), -1)


def rotate(v, angle):
    a, b = v[..., ::2], v[..., 1::2]
    co, si = angle.unbind(-1)
    return torch.stack((a * co - b * si, a * si + b * co), -1).flatten(-2)


def pool(x):
    return x.reshape(len(x), 32, 16, -1).mean(2)


def residual(x):
    groups = x.reshape(len(x), 32, 8, 2, 2)
    return (groups - groups.mean(2, keepdim=True)).reshape_as(x)


def signed(z):
    w = z.reshape(-1, 512, 4)
    return (w[..., 2] - w[..., 3]) * 0.5


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = 4
        width = 352
        self.dim = dim = 8 * self.heads
        size = 4 + 2 * dim
        self.qk = nn.Linear(4, 4 * dim)
        self.value = nn.Linear(4, 2 * dim, bias=False)
        # Shared per-bar features. A contextual FFN gates the same features over
        # each 16-bar interval without ever flattening positions into channels.
        self.context = nn.Sequential(
            nn.Linear(size, width),
            nn.SiLU(),
            nn.Linear(width, 4 * width),
            nn.SiLU(),
            nn.Linear(4 * width, width),
            nn.SiLU(),
            nn.Linear(width, size),
        )
        self.out = nn.Sequential(
            nn.Linear(size, width, bias=False),
            nn.Tanh(),
            nn.Linear(width, 1, bias=False),
        )
        pos = torch.arange(512, dtype=torch.float64)
        self.register_buffer("angle", frequency(pos))
        self.double()

    def attention(self, q, k, v):
        q, k, v = [h.reshape(len(h), 512, 4, 8).transpose(1, 2) for h in (q, k, v)]
        q, k = rotate(q, self.angle), rotate(k, self.angle)
        q, k, v = [h.reshape(-1, 16, 8) for h in (q, k, v)]
        a = (q @ k.transpose(1, 2) / math.sqrt(8)).softmax(-1)
        return (a @ v).reshape(-1, 4, 512, 8).transpose(1, 2).reshape(-1, 512, 32)

    def update(self, z):
        # Under log-price reflection s and its centered detail both reverse.
        s = z.reshape(-1, 512, 4)[..., :2]
        local = residual(s)
        x = torch.cat((s, local), -1)
        q1, k1, q2, k2 = self.qk(x.abs()).chunk(4, -1)
        v1, v2 = self.value(x).chunk(2, -1)
        a = self.attention(q1, k1, v1)
        b = self.attention(q2, k2, v2)
        h = torch.cat([x, a, b], -1)
        gate = 1 + self.context(pool(h.abs())).tanh()
        u = self.out((h.reshape(-1, 32, 16, h.size(-1)) * gate.unsqueeze(2))).squeeze(
            -1
        )
        u = u.tanh()
        return (u - u.mean(2, keepdim=True)).reshape(len(z), 512)

    def forward(self, z, reverse=False):
        if z.dtype != torch.float64 or z.ndim != 2 or z.shape[1] != 2048:
            raise ValueError("full state expected")
        g, b, u, d = z.reshape(-1, 512, 4).unbind(-1)
        t = self.update(z)
        if reverse:
            t = -t
        return torch.stack((g, b, u + t, d - t), -1).reshape(len(z), 2048)


class Cascade(nn.Module):
    def __init__(self, base, extra):
        super().__init__()
        self.base = base
        self.extra = extra

    def forward(self, x):
        return self.extra(self.base(x))

    def inverse(self, z):
        return self.base.inverse(self.extra(z, reverse=True))


def windows(x):
    # Explicit slices: fixed summation order for overlapping gradients.
    return torch.stack([x[:, i : i + 497] for i in range(16)], -1)


def center(x):
    return x - x.mean(-1, keepdim=True)


def targets(x):
    # Only called on CPU. No CUDA prefix-sum kernel in deterministic mode.
    change = x[..., 0] + x[..., 1]
    fixed = center(torch.asinh(center(change.reshape(-1, 32, 16)).cumsum(-1)))
    sliding = torch.asinh(center(windows(change.cumsum(1))))
    return fixed, sliding


def path_losses(z, fixed, sliding):
    h = signed(z)
    b = F.smooth_l1_loss(center(h.reshape(-1, 32, 16)), fixed)
    c = F.smooth_l1_loss(torch.asinh(center(windows(h))), sliding)
    return torch.stack([b, c])
