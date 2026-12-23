"""Same price in the same prefix: does it need a different coding function?"""

import torch
from torch import nn
from torch.nn import functional as F
from .net import Encoder, ff


class QuoteEncoder(Encoder):
    def __init__(self, n, d, arm):
        super().__init__(n, d, 8)
        del self.write, self.freq
        self.arm = arm
        self.begin = nn.Linear(1, d)
        self.condition = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.condition.weight)
        self.nonlinear = ff(d)
        self.finish = nn.Linear(d, 2)

    def forward(self, x, anchor, start=0):
        b, m, _ = x.shape
        assert 0 <= start < m <= len(self.i)
        row = self.i[start:m]
        age = row[:, None] - self.i
        present = age >= 0
        loc = age.clamp_min(0)
        # x contains the four observed relative quote values in O,H,L,C order.
        token = self.begin(x[:, loc, ..., None])
        if self.arm != "Q":
            o, h, lw, c = x.unbind(-1)
            path_input = torch.stack(
                (o, c, h - torch.maximum(o, c), torch.minimum(o, c) - lw), -1
            )
            hist, lag = self.history(path_input, start)
            ctx = self.condition(hist)
            if self.arm == "G":
                ctx = (ctx * (lag >= 0)[..., None]).sum(2, keepdim=True) / (row + 1)[
                    None, :, None, None
                ]
            elif self.arm == "L":
                ctx = ctx[:, self.i[: len(row), None], loc]
            else:
                raise ValueError(self.arm)
            token = token + ctx[:, :, :, None, :]
        values = self.finish(token + self.nonlinear(token))
        return pack(values, present, anchor, self.code)


def positive(x):
    # exp(asinh(x)); keep the branch derivative at the origin.
    mag = torch.where(x >= 0, x, -x)
    t = torch.hypot(torch.ones_like(x), x) + mag
    return torch.where(x >= 0, t, t.reciprocal())


def pack(values, present, anchor, code):
    # [parent, cutoff, age, field, feature]. Only the writer sees present.
    valid = present[None, :, :, None]
    if code == "two":
        a, d = values.unbind(-1)
        d = d * valid
        pairs = torch.stack(
            (positive(a) * valid, 1 + (d - d.mean((-1, -2), keepdim=True))), -1
        )
    else:
        assert code in ("ratio", "direction")
        u = values.squeeze(-1)
        pair = torch.stack((torch.ones_like(u), u), -1)
        pairs = pair / torch.hypot(torch.ones_like(u), u)[..., None] * valid[..., None]
    return (
        F.normalize(pairs.flatten(-3), dim=-1) * anchor.to(values.dtype)[:, None, None]
    )


def read_pairs(z, n, code):
    v = z.reshape(len(z), n, 4, 2)
    first, second = v.unbind(-1)
    used = first > 0
    ok = used[..., 0]
    if (
        not torch.isfinite(z).all()
        or (first < 0).any()
        or not (used == ok[..., None]).all()
        or not ok[:, 0].all()
        or (ok[:, 1:] & (~ok[:, :-1])).any()
    ):
        raise ValueError("Invalid price coordinates or non-contiguous history")
    if code == "two":
        scale = second.mean((1, 2))[:, None, None]
        if (scale <= 0).any():
            raise ValueError("Invalid normalization")
        t = torch.where(used, first / scale, 1.0)
        features = torch.stack(((t - t.reciprocal()) * 0.5, second / scale), -1)
    else:
        if ((~used) & (second != 0)).any():
            raise ValueError("Incomplete unit pair")
        if code == "ratio":
            u = second / torch.where(used, first, 1.0)
            features = torch.stack((u, torch.ones_like(u)), -1)
        else:
            assert code == "direction"
            den = torch.hypot(torch.where(used, first, 1.0), second)
            features = v.flip(-1) / den[..., None]
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite decoded representation")
    return ok, features


class QuoteDecoder(nn.Module):
    def __init__(self, n, d, code):
        super().__init__()
        self.code = code
        self.n = n
        self.begin = nn.Linear(2, d)
        self.nonlinear = ff(d)
        self.finish = nn.Linear(d, 1)

    def forward(self, z):
        ok, v = read_pairs(z, self.n, self.code)
        h = self.begin(v)
        return ok, self.finish(h + self.nonlinear(h)).squeeze(-1)


class QuoteNet(nn.Module):
    def __init__(self, n, d, arm, code):
        super().__init__()
        self.n = n
        self.encoder = QuoteEncoder(n, d, arm)
        self.encoder.code = code
        self.decoder = QuoteDecoder(n, d, code)
        if code != "two":
            layer = nn.Linear(d, 1)
            with torch.no_grad():
                layer.weight.copy_(self.encoder.finish.weight[:1])
                layer.bias.copy_(self.encoder.finish.bias[:1])
            self.encoder.finish = layer
