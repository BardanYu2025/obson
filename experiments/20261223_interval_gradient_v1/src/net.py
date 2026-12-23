"""32-bar synthetic instance of the one-vector architecture."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .identity import CFG
from .series import N


def rotate(x, angle):
    a, b = x.chunk(2, -1)
    c, s = angle.cos(), angle.sin()
    return torch.cat([a * c - b * s, b * c + a * s], -1)


def ff(d):
    return nn.Sequential(
        nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
    )


class Block(nn.Module):
    def __init__(self, d, h, pricing=True, path=False):
        super().__init__()
        self.h = h
        self.path = path
        self.qk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.value = nn.Linear(d, d)
        self.time = nn.Parameter(torch.rand(h, 1, d // (2 * h)) * math.pi)
        self.price = (
            nn.Parameter(torch.randn_like(self.time) * 0.25) if pricing else None
        )
        self.out = nn.Linear(d, d, bias=False)
        self.ff = ff(d)

    def forward(self, x, c=None):
        b, n, d = x.shape

        def heads(a):
            return a.reshape(b, n, self.h, -1).transpose(1, 2)

        q, k = self.qk(x).chunk(2, -1)
        v = heads(self.value(x))
        i = torch.arange(n)
        phi = self.time * i[:, None]
        if self.price is not None:
            phi = phi + self.price * c[:, None, :, None]
        else:
            assert c is None
        s = (
            rotate(heads(q), phi) @ rotate(heads(k), phi).transpose(-2, -1)
        ) / math.sqrt(d // self.h)
        if self.path:
            # Rows are old indices i, columns are k with i<k<j. Fixed j=n-1.
            end = s[:, :, -1:, :]
            s = (
                end
                - end.transpose(-2, -1)
                - s.diagonal(dim1=-2, dim2=-1).unsqueeze(-2)
                + s.transpose(-2, -1)
            )
            inside = (i[:, None] < i[None, :]) & (i[None, :] < n - 1)
            w = s.masked_fill(~inside, -1e30).softmax(-1) * inside
        else:
            w = s.softmax(-1)
        u = x + self.out((w @ v).transpose(1, 2).reshape(b, n, d))
        return u + self.ff(u)


def dual(x, h):
    b, n, d = x.shape
    if n == 1:
        return x
    t = x.reshape(b, n, h, d // h).transpose(1, 2)
    t = t / (1 + t.square().mean(-1, keepdim=True)).sqrt()
    q = t[:, :, -1:]
    k = t[:, :, :-1]
    a, bm = q + k, q - k
    u = (1 + a.square().sum(-1, keepdim=True)).sqrt()
    v = (1 + bm.square().sum(-1, keepdim=True)).sqrt()
    s = F.pad(2 * (k * q).sum(-1, keepdim=True) / (u + v), (0, 0, 0, 1))
    t = (s - s.mean(2, keepdim=True)).tanh()
    r = (t - t.mean(2, keepdim=True))[:, :, :-1]
    dk = r * (a / u + bm / v) / 2
    dq = (r * (a / u - bm / v) / 2).mean(2, keepdim=True)
    return x + 0.25 * torch.cat([dk, dq], 2).transpose(1, 2).reshape_as(x)


class State(nn.Module):
    def __init__(self):
        super().__init__()
        d, h, m = CFG["d"], CFG["heads"], CFG["content"]
        self.h = h
        self.lift = nn.Linear(4, d)
        self.row = ff(d)
        self.enc = Block(d, h)
        self.path = Block(d, h, path=True)
        self.p = nn.Parameter(torch.randn(N, m))
        self.v = nn.Linear(d, m, bias=False)
        self.u = nn.Linear(m, d, bias=False)
        self.dec = Block(d, h, pricing=False)
        self.out = nn.Linear(d, 4)
        self.questions = nn.Linear(m, 2 * sum(2 * N // s - 1 for s in CFG["spans"]))

    def encode(self, x):
        # Already measured in log bp relative to first open (fixed anchor 100).
        o, high, low, c = (x / CFG["unit"]).unbind(-1)
        h = self.lift(
            torch.stack(
                [o, c, high - torch.maximum(o, c), torch.minimum(o, c) - low], 2
            )
        )
        h = self.path(self.enc(h + self.row(h), c), c)
        y = dual(h, self.h)
        # A constant write normalization is absorbed by V.
        m = (self.v(y.flip(1)) * self.p).sum(1) / math.sqrt(N)
        return torch.cat([m.new_tensor([[N, 100.0]]).expand(len(x), -1), m], 1)

    def decode(self, z):
        if (
            z.size(1) != CFG["content"] + 2
            or not ((z[:, 0] == N) & (z[:, 1] == 100)).all()
        ):
            raise ValueError("not an independent synthetic state")
        y = self.u(z[:, None, 2:] * self.p).flip(1)
        out = self.out(self.dec(dual(y, self.h)))
        o, c, up, down = out.unbind(-1)
        o = F.pad(o[:, 1:], (1, 0))
        return CFG["unit"] * torch.stack(
            [
                o,
                torch.maximum(o, c) + F.softplus(up),
                torch.minimum(o, c) - F.softplus(down),
                c,
            ],
            2,
        )

    def forward(self, x, send):
        z = self.encode(x)
        m = z[:, 2:]
        return self.decode(z), self.questions(m if send else m.detach())

    def encoder(self):
        return [
            p
            for name, p in self.named_parameters()
            if not name.startswith(("u.", "dec.", "out.", "questions."))
        ]
