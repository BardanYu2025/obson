"""Keep a fixed price projection. The restricted reader only receives local cells."""

import torch
from torch import nn
import torch.nn.functional as F
from .data import fraction
from .identity import CFG
from .readout import rows
from .net import legal


def local_features(x):
    f = fraction(x)
    return torch.stack((f[:, :-1], f[:, 1:]), -1)


def pack(z, c, w):
    # Coordinates of the projected old state and new features kept in separate
    # FP32 cells. A hidden value cannot leak via a rounded subtraction.
    basis = w["basis"][:, :4]
    price = (rows(z).double() @ basis).float()
    assert price.shape == c.shape and c.dtype == z.dtype == torch.float32
    return torch.cat(
        (z[:, :8], torch.cat((price, c), -1).flatten(1), z[:, 8 + price.size(1) * 8 :]),
        1,
    )


def record(z):
    assert z.dtype == torch.float32 and z.size(1) == 4096 and torch.isfinite(z).all()
    return torch.frombuffer(
        bytearray(z.detach().numpy().tobytes()), dtype=torch.float32
    ).reshape(-1, 4096)


def quote(z, w):
    v = rows(z)[:, :, :4].double() @ w["basis"][:, :4].T
    p = v @ w["d"][:8].double() + w["d"][8].double()
    first = F.pad(F.pad(z[:, 3:8], (0, 1), value=1.0) @ w["first"], (1, 0))
    return torch.cat([first[:, None], p.float()], 1) * z[:, 2, None, None]


def price(z, w):
    return legal(quote(z, w))


def codes(z):
    return rows(z)[:, :, 4:]


def requests(c):
    # c[:,0] covers bars 0 and 1. For target 2 we give this cell only.
    # 63 other cells cover exactly bars 64..127 and no cross-boundary pair.
    assert c.ndim == 3 and c.size(1) == 127 and c.size(2) == 4
    return c[:, :63:3], c[:, 64:127].mean(1)


def target(x):
    return fraction(x)[:, 2:64:3]


class Model(nn.Module):
    def __init__(self, method):
        super().__init__()
        assert method in CFG["methods"]
        self.method = method
        h = CFG["width"]
        self.writer = nn.Sequential(nn.Linear(2, h), nn.SiLU(), nn.Linear(h, 4))
        self.reader = nn.Sequential(nn.Linear(8, h), nn.SiLU(), nn.Linear(h, 1))

    def ask(self, c, swap=False):
        a, g = requests(c)
        if self.method == "local":
            g = g * 0
        if swap:
            assert not self.training
            g = torch.roll(g, 1, 0)
        return self.reader(torch.cat([a, g[:, None].expand_as(a)], 2)).squeeze(-1)

    def loss(self, z, x, w):
        u = self.writer(local_features(x))
        if self.method == "fixed":
            u = u.detach()
        kept = pack(z, u, w)
        return (self.ask(codes(kept)) - target(x)).square().mean()
