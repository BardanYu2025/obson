"""Interleave the activation gates without adding any parameters or addresses."""

import torch
from torch import nn
import torch.nn.functional as F
from .identity import CFG
from .readout import quote


def body(x):
    return x[:, :, 3] - x[:, :, 0]


def opposite(x):
    assert x.size(1) % 2 == 0
    return x.roll(x.size(1) // 2, 1)


def activate(u, mode):
    gate = u
    if mode.startswith("cross"):
        gate = u.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
    return u * gate.sigmoid()


class Writer(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in CFG["methods"]
        self.mode = mode
        h = CFG["width"]
        self.token = nn.Linear(4, h)
        self.mix = nn.Linear(2 * h, h)
        self.out = nn.Linear(h, 8, bias=False)
        nn.init.zeros_(self.out.weight)

    def tokens(self, z, hidden, w):
        x = body(quote(z, w))
        assert x.shape == hidden.shape
        a = torch.stack([x, opposite(x), hidden.float(), opposite(hidden).float()], -1)
        return F.silu(self.token(a))

    def forward(self, z, hidden, w, swap=False):
        h = self.tokens(z, hidden, w)
        # Equal addresses for each pair, excluding its own contribution.
        b, n, d = h.shape
        assert n > 2 and n % 2 == 0
        halves = h.reshape(b, 2, n // 2, d)
        g = ((halves.sum(2, keepdim=True) - halves) / (n // 2 - 1)).reshape_as(h)
        if self.mode == "local":
            g = h
        if swap and self.mode != "local":
            # Counterfactual exchange within matched sets, in evaluation only.
            assert not self.training and b % 4 == 0
            g = g.reshape(-1, 4, n, d)[:, [1, 0, 3, 2]].reshape_as(h)
        u = self.mix(torch.cat([h, g], -1))
        delta = self.out(activate(u, self.mode)).flatten(1)[:, 3:]
        content = z[:, 3 : n * 8] + delta
        return torch.cat([z[:, :3], content, z[:, n * 8 :]], 1)


def record(z):
    assert z.dtype == torch.float32 and z.size(1) == 4096 and torch.isfinite(z).all()
    return torch.frombuffer(
        bytearray(z.detach().numpy().tobytes()), dtype=torch.float32
    ).view(-1, 4096)


def losses(m, w, x, z, zm, mask):
    no = torch.zeros_like(mask)
    full = m(z, no, w)
    incomplete = m(zm, mask, w)
    y = quote(full, w)
    err = y - x / z[:, 2, None, None]
    coord = err[:, :, 1:] - err[:, :, :1]
    p = (err.abs().sum() + coord.abs().sum()) / (len(x) * (7 * x.size(1) - 1))
    diff = body(quote(incomplete, w)) - body(x) / zm[:, 2:3]
    q = diff[mask].square().mean()
    return p, q
