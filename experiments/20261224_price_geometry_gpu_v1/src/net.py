"""Left-padded endpoint encoder and self-contained price decoder."""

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


class State(nn.Module):
    def __init__(self):
        super().__init__()
        d, h, m = CFG["d"], CFG["heads"], CFG["content"]
        self.h = h
        self.lift = nn.Linear(4, d)
        self.row = ff(d)
        self.enc = nn.ModuleList(Block(d, h) for _ in range(3))
        self.path = Block(d, h, path=True)
        self.p = nn.Parameter(torch.randn(N, m))
        self.v = nn.Linear(d, m, bias=False)
        self.u = nn.Linear(m, d, bias=False)
        self.dec = nn.ModuleList(Block(d, h, pricing=False) for _ in range(4))
        self.out = nn.Linear(d, 4)

    def encode(self, x, mask, trace=None):
        o, hi, lo, c = (x / CFG["unit"]).unbind(-1)
        h = self.lift(
            torch.stack([o, c, hi - torch.maximum(o, c), torch.minimum(o, c) - lo], 2)
        )
        h = (h + self.row(h)) * mask[:, :, None]
        if trace is not None:
            trace.append(h)
        for block in self.enc:
            h = block(h, mask, c)
        h = self.path(h, mask, c)
        if trace is not None:
            trace.append(h)
        y = dual(h, self.h, mask)
        if trace is not None:
            trace.append(y)
        return (self.v(y.flip(1)) * self.p[: x.size(1)] * mask.flip(1)[:, :, None]).sum(
            1
        ) / mask.sum(1, keepdim=True).float().sqrt()

    def decode(self, m, mask):
        y = self.u(m[:, None, :] * self.p[: mask.size(1)]).flip(1) * mask[:, :, None]
        h = dual(y, self.h, mask)
        for block in self.dec:
            h = block(h, mask)
        o, c, up, down = self.out(h).unbind(-1)
        o = o * (mask.long().cumsum(1) > 1)
        return (
            CFG["unit"]
            * torch.stack(
                [
                    o,
                    torch.maximum(o, c) + F.softplus(up),
                    torch.minimum(o, c) - F.softplus(down),
                    c,
                ],
                2,
            )
            * mask[:, :, None]
        )


def relative(q, lengths):
    index = torch.arange(q.size(1), device=q.device)[None, :]
    first = q.size(1) - lengths
    mask = index >= first[:, None]
    anchor = q[torch.arange(len(q), device=q.device), first, 0]
    x = (
        torch.where(
            mask[:, :, None], q.double() / anchor.double()[:, None, None], 1.0
        ).log()
        * 1e4
    )
    return x.float(), mask, anchor


def independent(model, z, width=None):
    """Read one or more canonical stored records. No per-window side inputs."""
    if z.ndim != 2 or z.shape[1] != 4096 or z.dtype != torch.float32:
        raise ValueError("FP32 state expected")
    n = z[:, 0].long()
    if width is None:
        width = int(n.max())
    if not 1 <= width <= 512 or not bool(
        (
            torch.isfinite(z).all()
            & (z[:, 1] > 0).all()
            & (z[:, 0] == n).all()
            & (n >= 1).all()
            & (n <= width).all()
        )
    ):
        raise ValueError("bad header")
    valid = torch.arange(width, device=z.device)[None, :] >= width - n[:, None]
    m = model.change.inverse(z[:, 2:])
    bp = model.price.decode(m, valid)
    return bp, m, z[:, 1, None, None].double() * torch.exp(bp.double() / 1e4)
