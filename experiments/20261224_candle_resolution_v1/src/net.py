import math
import torch
from torch import nn
from torch.nn import functional as F
from .identity import CFG

N = CFG["n"]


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

    def forward(self, x, mask, c=None, shape=None, point=False):
        if point:
            return x + self.ff(x)
        b, n, d = x.shape

        def heads(a):
            return a.reshape(b, n, self.h, -1).transpose(1, 2)

        q, k = self.qk(x).chunk(2, -1)
        v = heads(self.value(x))
        i = torch.arange(n, device=x.device)
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        phi = self.time * pos[:, None, :, None]
        if self.price is not None:
            phi = phi + self.price * c[:, None, :, None]
        else:
            assert c is None
        if shape is not None:
            phi = phi + torch.einsum("bnr,hfr->hbnf", shape, self.basis).transpose(0, 1)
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
            inside = inside & mask[:, None, :, None]
            w = s.masked_fill(~inside, -1e30).softmax(-1) * inside
        else:
            w = s.masked_fill(~mask[:, None, None, :], -1e30).softmax(-1)
        u = x + self.out((w @ v).transpose(1, 2).reshape(b, n, d))
        return (u + self.ff(u)) * mask[:, :, None]


def dual(x, h, mask):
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
    valid = mask[:, None, :, None]
    length = valid.sum(2, keepdim=True)
    t = (s - (s * valid).sum(2, keepdim=True) / length).tanh() * valid
    r = ((t - t.sum(2, keepdim=True) / length) * valid)[:, :, :-1]
    dk = r * (a / u + bm / v) / 2
    dq = (r * (a / u - bm / v) / 2).sum(2, keepdim=True) / (length - 1).clamp_min(1)
    return x + 0.25 * torch.cat([dk, dq], 2).transpose(1, 2).reshape_as(x)


def shape_coordinates(x):
    # Translation and positive scale invariant. Flat candles are assigned zero.
    o, h, lower, c = x.unbind(-1)
    r = h - lower
    return (
        torch.stack([o - c, h - c, lower - c], -1)
        / torch.where(r > 0, r, 1.0)[:, :, None]
    )


def contact(r):
    # Choose the right derivative at the boundary.
    w = torch.where(r >= 0, r, 0.0)
    return w, w - r


class State(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in CFG["arms"]
        d, h = CFG["d"], CFG["heads"]
        self.arm = arm
        self.addressed = arm not in "AB"
        self.point = arm == "P"
        self.h = h
        self.lift = nn.Linear(4, d)
        self.row = ff(d)
        self.enc = nn.ModuleList([Block(d, h), Block(d, h, path=True)])
        self.dec = nn.ModuleList(Block(d, h, pricing=False) for _ in range(2))
        self.out = nn.Linear(d, 4)
        m = 8 if self.addressed else 4094
        self.v = nn.Linear(d, m, bias=False)
        self.u = nn.Linear(m, d, bias=False)
        if not self.addressed:
            self.p = nn.Parameter(torch.randn(N, m))
        if arm == "E":
            for block in self.enc:
                block.basis = nn.Parameter(torch.zeros(h, d // (2 * h), 3))

    def write(self, y):
        b, n, _ = y.shape
        if self.addressed:
            # Pack 8 per position, omit two coordinates at first known open.
            return F.pad(self.v(y).reshape(b, -1)[:, 2:], (0, 8 * (N - n)))
        return (self.v(y.flip(1)) * self.p[:n]).sum(1) / math.sqrt(n)

    def read(self, m, n):
        if self.addressed:
            return self.u(F.pad(m[:, : 8 * n - 2], (2, 0)).reshape(-1, n, 8))
        return self.u(m[:, None, :] * self.p[:n]).flip(1)

    def encode(self, x):
        # Relative log bp. A single length per batch. The anchor is a fixed 100.
        b, n, _ = x.shape
        assert 1 <= n <= N and (x[:, 0, 0] == 0).all()
        mask = torch.ones(b, n, dtype=torch.bool)
        o, hi, lo, c = (x / CFG["unit"]).unbind(-1)
        h = self.lift(
            torch.stack([o, c, hi - torch.maximum(o, c), torch.minimum(o, c) - lo], -1)
        )
        h = h + self.row(h)
        shape = shape_coordinates(x) if self.arm == "E" else None
        for block in self.enc:
            h = block(h, mask, c, shape, self.point)
        y = h if self.point else dual(h, self.h, mask)
        return torch.cat([x.new_tensor([[n, 100.0]]).expand(b, -1), self.write(y)], 1)

    def decode(self, z):
        assert z.ndim == 2 and z.shape[1] == 4096 and z.dtype == torch.float32
        n = int(z[0, 0])
        assert 1 <= n <= N and (z[:, 0] == n).all() and (z[:, 1] > 0).all()
        mask = torch.ones(len(z), n, dtype=torch.bool)
        h = self.read(z[:, 2:], n)
        if not self.point:
            h = dual(h, self.h, mask)
        for block in self.dec:
            h = block(h, mask, point=self.point)
        o, c, ru, rd = self.out(h).unbind(-1)
        o = o * (torch.arange(n) > 0)
        r = torch.stack([ru, rd], -1)
        if self.arm in "AC":
            w, pen = F.softplus(r), torch.zeros_like(r)
        else:
            w, pen = contact(r)
        y = torch.stack(
            [o, torch.maximum(o, c) + w[:, :, 0], torch.minimum(o, c) - w[:, :, 1], c],
            -1,
        )
        return y * CFG["unit"], pen * CFG["unit"]

    def forward(self, x):
        y, pen = self.decode(self.encode(x))
        return ((y - x).abs().sum() + pen.sum()) / (x.size(0) * (4 * x.size(1) - 1))
