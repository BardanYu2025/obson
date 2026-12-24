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

    def forward(self, x, mask, c=None):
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


def unit(x):
    # A single causal window, relative log bp. No period or tick information.
    # Accumulate on FP64 operands before storing the single FP32 unit.
    x = x.double()
    widths = x[:, :, 1] - x[:, :, 2]
    gaps = F.pad((x[:, 1:, 0] - x[:, :-1, 3]).abs(), (1, 0))
    s = (widths + gaps).mean(1)
    return torch.where(s > 0, s, 1.0).float()


def features(x):
    o, h, lo, c = x.unbind(-1)
    return torch.stack([o, h - o, lo - o, c - o], -1)


def legal(x):
    o, h, lo, c = x.unbind(-1)
    return torch.stack(
        [
            o,
            torch.maximum(h, torch.maximum(o, c)),
            torch.minimum(lo, torch.minimum(o, c)),
            c,
        ],
        -1,
    )


def price_loss(y, x, s):
    # Raw quotes and local displacements; constrain output only for use.
    err = y - x
    coord = err[:, :, 1:] - err[:, :, :1]
    n = x.size(1)
    return (
        (err.abs().sum((1, 2)) + coord.abs().sum((1, 2))) / ((7 * n - 1) * s)
    ).mean()


class State(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in CFG["arms"]
        self.arm = arm
        self.h = h = CFG["heads"]
        d = CFG["d"]
        self.lift = nn.Linear(4, d)
        self.row = ff(d)
        self.enc = nn.ModuleList([Block(d, h), Block(d, h, path=True)])
        self.dec = nn.ModuleList([Block(d, h, pricing=False) for _ in range(2)])
        # All three residuals start silent. No price supplied to the decoder.
        self.gates = nn.Parameter(torch.zeros(3))
        self.key = nn.Linear(d, h, bias=False)
        self.value = nn.Linear(3 * d, d, bias=False)
        self.merge = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, 8, bias=False)
        self.u = nn.Linear(8, d, bias=False)
        self.out = nn.Linear(d, 4)
        self.ask = nn.Linear(8, 2)

    def context(self, h):
        b, n, d = h.shape
        if n == 1:
            return torch.zeros_like(h[:, :1])
        mid = h[:, :-1]
        before = F.pad(mid[:, :-1], (0, 0, 1, 0))
        after = h[:, 1:]
        if self.arm == "K":
            before = after = mid
        # Match at one bar. Learn which of three adjacent values to return.
        val = self.value(torch.cat([before, mid, after], 2)).reshape(
            b, n - 1, self.h, -1
        )
        w = self.key(mid).softmax(1) - 1 / (n - 1)
        return self.merge((w[:, :, :, None] * val).sum(1).reshape(b, 1, d))

    def encode(self, x):
        b, n, _ = x.shape
        assert 1 <= n <= N and (x[:, 0, 0] == 0).all()
        s = unit(x) if self.arm != "F" else x.new_full((b,), CFG["unit"])
        a = x / s[:, None, None]
        base = self.lift(features(a))
        local = base + self.gates[0] * self.row(base)
        if self.arm == "P":
            h = local
        else:
            valid = torch.ones(b, n, dtype=torch.bool)
            h = local
            for block in self.enc:
                h = block(h, valid, a[:, :, 3])
            h = local + self.gates[1] * (dual(h, self.h, valid) - local)
            h = h + self.context(local)
        m = F.pad(self.v(h).flatten(1)[:, 3:], (0, 8 * (N - n)))
        return torch.cat([x.new_tensor([[n, 100.0]]).expand(b, -1), s[:, None], m], 1)

    def unpack(self, z):
        assert z.dtype == torch.float32 and z.ndim == 2 and z.size(1) == 4096
        n = int(z[0, 0])
        assert 1 <= n <= N and (z[:, 0] == n).all() and (z[:, 1:3] > 0).all()
        return F.pad(z[:, 3 : n * 8], (3, 0)).reshape(len(z), n, 8)

    def decode(self, z):
        a = self.unpack(z)
        h = self.u(a)
        if self.arm != "P":
            mask = torch.ones(len(z), a.size(1), dtype=torch.bool)
            u = dual(h, self.h, mask)
            for block in self.dec:
                u = block(u, mask)
            h = h + self.gates[2] * (u - h)
        out = self.out(h)
        # First open is exactly the quote anchor.
        o, hi, lo, c = out.unbind(2)
        raw = (
            torch.stack([o * (torch.arange(a.size(1)) > 0), hi, lo, c], 2)
            * z[:, 2, None, None]
        )
        return legal(raw), raw

    def predict(self, z):
        # Affine in content. No truthful address or maximum, no decoder.
        a = self.unpack(z)
        assert a.size(1) > 1
        return self.ask(a[:, 1:].mean(1))

    def losses(self, x, event):
        z = self.encode(x)
        _, raw = self.decode(z)
        price = price_loss(raw, x, z[:, 2])
        q = self.encode(event)
        _, raw = self.decode(q)
        other = price_loss(raw, event, q[:, 2])
        target = label(event) / q[:, 2:3].detach()
        pred = self.predict(q if self.arm in ("J", "K") else q.detach())
        return 0.5 * (price + other), (pred - target).abs().mean()


def label(x):
    idx = torch.stack([x[:, :-1, 1].argmax(1), x[:, :-1, 2].argmin(1)], 1)
    return x[:, :, 3].gather(1, idx + 1)
