"""A final temporal shear. Only unchanged coordinates are used as conditions."""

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
    def __init__(self, kind, width):
        super().__init__()
        if kind not in ("blocks", "local", "dense", "multi"):
            raise ValueError(kind)
        self.kind = kind
        self.heads = 4 if width >= 128 else 1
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
        self.register_buffer("centers", frequency(pos.reshape(32, 16).mean(1)))
        self.double()

    def attention(self, q, k, v, mode):
        if mode == "blocks":
            q = pool(q)
        if mode in ("multi", "blocks"):
            k, v = pool(k), pool(v)
        q, k, v = [
            h.reshape(len(h), h.shape[1], self.heads, 8).transpose(1, 2)
            for h in (q, k, v)
        ]
        q = rotate(q, self.centers if mode == "blocks" else self.angle)
        k = rotate(k, self.centers if mode in ("multi", "blocks") else self.angle)
        if mode == "local":
            q, k, v = [h.reshape(-1, 16, 8) for h in (q, k, v)]
            q, k, v = [h[:, None] for h in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v)
        n = 32 if mode == "blocks" else 512
        y = y.reshape(-1, self.heads, n, 8).transpose(1, 2).reshape(-1, n, self.dim)
        if mode == "blocks":
            return y.repeat_interleave(16, dim=1)
        return y

    def update(self, z):
        # Under log-price reflection s and its centered detail both reverse.
        s = z.reshape(-1, 512, 4)[..., :2]
        local = residual(s)
        x = torch.cat((s, local), -1)
        q1, k1, q2, k2 = self.qk(x.abs()).chunk(4, -1)
        v1, v2 = self.value(x).chunk(2, -1)
        inner = "local" if self.kind == "multi" else self.kind
        a = self.attention(q1, k1, v1, inner)
        b = self.attention(q2, k2, v2, self.kind)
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


def bridge(x):
    # Training target only. Close log path relative to the straight chord
    # from the previous close (first open for block 0) to the last close.
    change = (x[:, :, 0] + x[:, :, 1]).view(-1, 32, 16)
    path = (change - change.mean(2, keepdim=True)).cumsum(2)
    curve = torch.asinh(path)
    return (curve - curve.mean(2, keepdim=True)).reshape(-1, 512)


def order_loss(z, x):
    p = signed(z).reshape(-1, 32, 16)
    p = p - p.mean(2, keepdim=True)
    return F.smooth_l1_loss(p.flatten(1), bridge(x))
