"""A per-endpoint dyadic encoder, either all sliding outputs or one exact tree per endpoint."""

import torch
from torch import nn
from torch.nn import functional as F


def rotation(phase, width):
    a = phase[..., None] * (
        10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
    )
    return torch.stack([a.cos(), a.sin()], -1)


def rotate(x, trig):
    c, s = trig.unbind(-1)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class Merge(nn.Module):
    def __init__(self, d, nhead, span):
        super().__init__()
        self.width = d // nhead
        self.heads = nhead
        self.pair = nn.Linear(2 * d, d, bias=False)
        with torch.no_grad():
            for m in self.pair.weight.chunk(2, dim=1):
                nn.init.orthogonal_(m)
            self.pair.weight.mul_(0.5**0.5)
        self.join = nn.Parameter(torch.randn(d) / (2 * span) ** 0.5)
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d)
        )
        self.register_buffer("trig", rotation(torch.tensor(-span), self.width).float())

    def forward(self, old, recent, gap):
        u = self.pair(torch.cat((old, recent), -1)) + gap * self.join
        a, b = self.norm(old), self.norm(recent)
        k1, v1 = self.kv(a).chunk(2, -1)
        k2, v2 = self.kv(b).chunk(2, -1)

        def heads(x):
            return x.unflatten(-1, (self.heads, self.width))

        value = (heads(self.q(b)) * (rotate(heads(k1), self.trig) - heads(k2))).sum(
            -1, keepdim=True
        ) / self.width**0.5
        gate = value.sigmoid()
        mixing = (gate * heads(v1) + (1 - gate) * heads(v2)).flatten(-2)
        y = u + 0.2 * self.out(mixing)
        return y + 0.2 * self.ff(y)


class Read(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.width = d // heads
        self.heads = heads
        self.pre = nn.LayerNorm(d, elementwise_affine=False)
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]

    def forward(self, h):
        u = self.pre(h)
        return h + 0.5 * (self.v(F.gelu(self.q(u))) + self.o(F.gelu(self.k(u))))


class Encoder(nn.Module):
    def __init__(self, d=512, heads=8):
        super().__init__()
        if d % heads or (d // heads) % 2:
            raise ValueError()
        self.d = d
        self.stem = nn.Linear(4, d)
        self.sensor = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([Merge(d, heads, 2**k) for k in range(9)])
        self.read = Read(d, heads)

    def forward(self, x, shown=None, stream=False, taps=None):
        if (
            x.ndim != 3
            or x.shape[-1] != 4
            or x.size(1) < 512
            or (not stream and x.size(1) != 512)
        ):
            raise ValueError("full window expected")
        if shown is None:
            shown = torch.ones_like(x[..., 0], dtype=torch.bool)
        vis = shown[..., None]
        val = torch.cat((x[..., 1:] * vis, vis.to(x)), -1)
        h = self.stem(val) + 0.2 * self.sensor(val)
        g = x[:, 1:, :1] * (vis[:, 1:] & vis[:, :-1])
        if taps is not None:
            if stream:
                raise ValueError("layer observations require one fixed window")
            taps.append(h)
        for k, block in enumerate(self.layers):
            s = 2**k
            if stream:
                # Group i covers consecutive leaves [i,i+s). No preceding-window gap.
                n = h.size(1) - s
                h = block(h[:, :-s], h[:, s:], g[:, s - 1 : s - 1 + n])
            else:
                h = block(h[:, ::2], h[:, 1::2], g[:, s - 1 :: 2 * s])
            if taps is not None:
                taps.append(h)
        return self.read(h if stream else h[:, 0])
