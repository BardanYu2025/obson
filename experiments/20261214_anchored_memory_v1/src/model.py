"""Frozen 8-edge cells and legacy readers from the preceding synthetic run."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def dct(n, k):
    pos = torch.arange(n, dtype=torch.float64) + 0.5
    wave = torch.arange(k, dtype=torch.float64)[:, None]
    basis = torch.cos((math.pi / n) * wave * pos) * math.sqrt(2 / n)
    basis[0] /= math.sqrt(2)
    return basis.float()


def cells(x):
    return F.pad(x, (1, 0)).reshape(-1, 64, 8)


def edges(a):
    return a.flatten(1)[:, 1:]


def choose(gains):
    # Each cell's second optional coordinate has no higher priority than the first.
    # Stable sort enforces the prefix rule also for ties. Pack by time, not priority.
    i = gains.detach().flatten(1).argsort(dim=1, descending=True, stable=True)[:, :64]
    return i.sort(1).values


def scatter(prefix, extras, index):
    val = prefix.new_zeros(len(prefix), 128).scatter(1, index, extras)
    flags = torch.zeros_like(val).scatter(1, index, torch.ones_like(extras))
    return torch.cat([prefix, val.reshape(-1, 64, 2)], dim=2), flags.reshape(-1, 64, 2)


class Memory(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        if mode not in ["plain", "split"]:
            raise ValueError(mode)
        self.split = mode == "split"
        self.register_buffer("basis", dct(8, 4))
        self.encoder = nn.Sequential(
            nn.Linear(8, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 4),
        )
        self.decoder = nn.Sequential(
            nn.Linear(6, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 8),
        )
        self.gate = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 2))
        # All arms start from the same untrained low-frequency local projection.
        for block in (self.encoder, self.decoder):
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)

    def write(self, x):
        a = cells(x)
        raw = a @ self.basis.T
        h = a - a.mean(-1, keepdim=True) if self.split else a
        offset = self.encoder(h)
        if self.split:
            offset = F.pad(offset[..., 1:], (1, 0))
        return raw + offset

    def priority(self, prefix):
        h = prefix.detach()
        g = self.gate(torch.cat((h, h.abs()), dim=-1))
        # Nonnegative decreasing marginal utility by construction.
        return torch.stack(
            [F.softplus(g[..., 0]), F.softplus(g[..., 0]) * g[..., 1].sigmoid()], -1
        )

    def addresses(self, prefix, adaptive):
        if adaptive:
            return choose(self.priority(prefix))
        return torch.arange(0, 128, 2, device=prefix.device)[None, :].expand(
            len(prefix), -1
        )

    def encode(self, x, adaptive):
        h = self.write(x)
        prefix = h[:, :, :2]
        i = self.addresses(prefix, adaptive)
        stored = h[:, :, 2:].flatten(1).gather(1, i)
        return torch.cat([prefix.flatten(1), stored], dim=1)

    def reconstruct(self, v, flag):
        h = F.pad(v[..., 1:], (1, 0)) if self.split else v
        corr = self.decoder(torch.cat((h, flag), dim=-1))
        if self.split:
            corr = corr - corr.mean(-1, keepdim=True)
        return v @ self.basis + corr

    def decode(self, z, adaptive):
        if z.ndim != 2 or z.shape[1] != 192:
            raise ValueError("expected one 192-vector")
        prefix = z[:, :128].reshape(-1, 64, 2)
        index = self.addresses(prefix, adaptive)
        h, flags = scatter(prefix, z[:, 128:], index)
        return edges(self.reconstruct(h, flags))


class Arithmetic:
    def __init__(self, mode):
        self.mode = mode
        self.basis = dct(511, 192) if mode == "low" else dct(8, 3)

    def encode(self, x):
        if self.mode == "low":
            return x @ self.basis.T
        return (cells(x) @ self.basis.T).flatten(1)

    def decode(self, z):
        if self.mode == "low":
            return z @ self.basis
        return edges(z.reshape(-1, 64, 3) @ self.basis)
