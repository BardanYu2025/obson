"""Causal support queries. No supervised addresses, event classes or ordering labels."""

import torch
from torch import nn
from .attention import rounded, timeline, Memory
from .train import cost


def simplex(x):
    y = x.sort(-1, descending=True).values
    d = (y.cumsum(-1) - 1) / torch.arange(1, 5)
    idx = (y > d).long().sum(-1, keepdim=True) - 1
    return (x - d.gather(1, idx)).clamp_min(0)


def surrounding(p, index):
    # Both sides are in the closed history. Never include the terminal candle.
    row = torch.arange(len(p))[:, None, None]
    pos = index[:, :, None] + torch.cat([torch.arange(-8, 0), torch.arange(1, 9)])
    good = (pos >= 0) & (pos < 511)
    diff = p[row, pos.clamp(0, 510), 3] - p[row, index[:, :, None], 3]
    return torch.asinh(diff / 100) * good, good


def projection(x):
    return rounded(255 * x / (1 + x.abs())) / 255


def lookup(p, weights, span):
    # No order or target high/low is given to the selector.
    rows = p[:, 511 - span : 511].double()
    score = (rows @ weights.double().T) * rows.new_tensor([1, -1])
    value, index = score.max(1)
    return value.float(), index + 511 - span


def packed(q, z, aux):
    codes = aux.long()
    assert codes.shape == (len(q), 20) and codes.min() >= 0 and codes.max() < 1024
    power = 2 ** torch.arange(10)
    word = z.clone()
    digits = ((codes[..., None] & power) > 0).reshape(len(q), 200)
    word[:, 300:500, 1] = 2 * q[:, 300:500, 1] + digits
    return word


def unpacked(word):
    # Always restore the original 300-bit record before either original read.
    z = word.clone()
    bits = z[:, 300:500, 1].long().remainder(2).reshape(-1, 20, 10)
    out = (bits * (2 ** torch.arange(10))).sum(-1)
    z[:, 300:500, 1] = torch.floor(z[:, 300:500, 1] / 2)
    return z, out


class Focus(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2, 4) * 0.015)
        self.encoder = nn.Sequential(nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 4))
        self.decoder = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 16))

    def mix(self):
        return simplex(self.w)

    def encode(self, y, good):
        # One scalar preserves 10 bits. Quantize before any probe.
        return (
            rounded(511 * torch.tanh(self.encoder(torch.cat((y, good.float()), -1))))
            / 511
        )

    def objective(self, x, span):
        p = timeline(x).float()
        v, at = lookup(p, self.mix(), span)
        h = p[:, 511 - span : 511]
        target = torch.stack((h[:, :, 1].amax(1), -h[:, :, 2].amin(1)), 1)
        bounds = cost((v - target) / 128, torch.zeros_like(v))
        # Normalize errors to the same grid. No gradient through the chosen position.
        _, full = lookup(p, self.mix().detach(), 511)
        y, good = surrounding(p, full)
        guess = self.decoder(self.encode(y, good))
        recon = ((guess - y).square() * good).sum() / good.sum()
        adj = good[..., 1:] & good[..., :-1]
        local = ((guess.diff(dim=-1) - y.diff(dim=-1)).square() * adj).sum() / adj.sum()
        return bounds, 0.75 * recon + 0.25 * local

    def slots(self, p, weights=None, override=None, mode="learn"):
        if weights is None:
            weights = self.mix()
        stats = []
        locations = []
        for n in [32, 511]:
            v, at = lookup(p, weights, n)
            # Overrides receive indices only. Re-gather actual values, never inject true labels.
            if override is not None or mode == "shift":
                at = (
                    override[n]
                    if override is not None
                    else 511 - n + ((at - (511 - n) + n // 2) % n)
                )
                v = (p[torch.arange(len(p))[:, None], at] * weights).sum(
                    -1
                ) * p.new_tensor([1, -1])
            locations.append(at)
            pivots = torch.stack((p[:, -1, [1, 2]], p[:, -1, 3:4].expand(-1, 2)), 2)
            off = v[:, :, None] - pivots * p.new_tensor([1, -1])[None, :, None]
            stats.extend([255 * projection(off).flatten(1), at.float() - 255])
        y, good = surrounding(p, locations[1])
        if mode == "bin":
            code = rounded(511 * torch.tanh(y.reshape(len(p), 2, 4, 4).mean(-1)))
        elif mode == "dct":
            a = torch.arange(16).float() + 0.5
            basis = torch.cos(torch.pi / 16 * torch.arange(4)[:, None] * a)
            code = rounded(511 * torch.tanh(y @ basis.T / 8))
        elif mode == "none":
            code = torch.zeros(len(p), 2, 4)
        else:
            code = 511 * self.encode(y, good)
        code = rounded(torch.cat(stats + [code.flatten(1)], 1))
        return code.long() + 512, locations


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = Memory()
        self.focus = Focus()

    def stored(self, x):
        z = self.base(x, True)
        aux, _ = self.focus.slots(timeline(x).float())
        return packed(x, z, aux)

    def readback(self, w):
        z, code = unpacked(w)
        return self.base.recover(z, True), self.base.read(z), (code - 512).float() / 511
