"""Time address initialization, never initialize a price or a price inverse."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .net import Encoder, Attention


def orthogonal(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(
        torch.randn(n, n, generator=gen, dtype=torch.float64)
    ).Q.float()


class Basis(nn.Module):
    def __init__(self, start):
        super().__init__()
        self.register_buffer("start", start.contiguous().clone())
        self.change = nn.Parameter(torch.zeros_like(self.start))

    def forward(self):
        return self.start + self.change / math.sqrt(len(self.start))


def chart(slots, anchor, a):
    # A signal-independent constant keeps the scale of all centered features.
    v = slots - slots.mean(-1, keepdim=True)
    return (
        F.normalize((1.0 + a @ v).flatten(-2), dim=-1) * anchor.float()[:, None, None]
    )


def unpack(z, b):
    coded = z / z.mean(-1, keepdim=True) - 1.0
    return b @ coded.reshape(len(z), len(b), 8)


class Writer(Encoder):
    def __init__(self, n, d, a):
        super().__init__(n, d, 8)
        del self.freq
        self.basis = Basis(a)

    def forward(self, x, anchor, start=0):
        h, lag = self.history(x, start)
        # closed bar t, historical age j -> source t-j. Future rows never enter.
        time = self.i[start : x.size(1)]
        where = time[:, None] - self.i
        values = self.write(h)[:, self.i[: len(lag), None], where.clamp_min(0)]
        return chart(values * (where >= 0)[..., None], anchor, self.basis())


class Reader(nn.Module):
    def __init__(self, n, d, b):
        super().__init__()
        self.basis = Basis(b)
        self.project = nn.Linear(8, d)
        self.summary = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, 1))
        self.attn = Attention(d)
        self.level = nn.Linear(d, 1)
        self.out = nn.Linear(d, 4)
        self.register_buffer("age", torch.arange(n))

    def forward(self, z, backup=False):
        slots = unpack(z, self.basis())
        score = self.summary(slots).squeeze(-1).cumsum(1)
        ok = self.age <= score.argmax(dim=1, keepdim=True)
        x = self.project(slots).flip(1)
        keep = ok.flip(1)
        if backup:
            x = torch.cat((x, x))
            keep = torch.cat((keep, torch.ones_like(keep)))
        out = self.attn(x, self.level(x).squeeze(-1), keep[:, None, :])
        o, c, h, low_raw = self.out(out.flip(1)).unbind(-1)
        quote = torch.stack(
            (o, torch.maximum(o, c) + h.abs(), torch.minimum(o, c) - low_raw.abs(), c),
            -1,
        )
        return score, ok, quote[: len(z)], quote[len(z) :]


class Frame(nn.Module):
    def __init__(self, n, d, seed, arm):
        super().__init__()
        assert arm in ("J", "R", "P", "U")
        self.n = n
        q = orthogonal(n, seed + 3010)
        self.encoder = Writer(n, d, q)
        self.decoder = Reader(n, d, (orthogonal(n, seed + 4010) if arm == "U" else q).T)
        # Same nonlinear unary blocks in the pointwise control.
        residual = [self.encoder.f[-1]]
        for module in self.modules():
            if isinstance(module, Attention):
                residual.extend([module.out, module.ff[-1]])
        for layer in residual:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if arm == "P":
            self.point(True)
            for m in (self.encoder, self.decoder):
                m.basis.change.requires_grad_(False)

    def point(self, flag):
        for m in self.modules():
            if isinstance(m, Attention):
                m.point = flag
