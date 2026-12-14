"""One fixed-width row. Extra detail locations are derived from its stored prefix."""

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

    def variants(self, x):
        # Vectorize the local trials of giving a cell zero, one or two extras.
        h = self.write(x)
        flags = h.new_tensor([[0, 0], [1, 0], [1, 1]])[None, None, :, :].expand(
            len(h), 64, -1, -1
        )
        v = torch.cat(
            (h[:, :, None, :2].expand(-1, -1, 3, -1), h[:, :, None, 2:] * flags), dim=-1
        )
        decoded = self.reconstruct(v, flags)
        return decoded, self.priority(h[:, :, :2])


def pick(variants, index):
    n = torch.zeros((len(index), 64), device=index.device, dtype=index.dtype)
    n.scatter_add_(1, index // 2, torch.ones_like(index))
    code = variants.gather(2, n[:, :, None, None].expand(-1, -1, 1, 8)).squeeze(2)
    return edges(code)


def span_error(err):
    total = F.pad(err.cumsum(1), (1, 0))
    return (
        sum((total[:, k:] - total[:, :-k]).square().mean() / k for k in (4, 16)) * 0.5
    )


def objective(net, x):
    trials, score = net.variants(x)
    fixed = edges(trials[:, :, 1])
    adaptive = pick(trials, choose(score))
    pred = torch.cat((fixed, adaptive))
    target = x.repeat(2, 1)
    # Auxiliary training of all local rates; padded first coordinate has no target.
    local_target = cells(x)[:, :, None, :]
    local = (trials - local_target).square() + 0.25 * (
        torch.tanh(trials / 0.35) - torch.tanh(local_target / 0.35)
    ).square()
    valid = cells(torch.ones_like(x))[:, :, None, :]
    err = (local * valid).sum(-1) / valid.sum(-1)
    marginal = (err[:, :, :-1] - err[:, :, 1:]).detach()
    out = dict(
        edge=0.75 * (pred - target).square().mean() + 0.25 * err.mean(),
        direction=(torch.tanh(pred / 0.35) - torch.tanh(target / 0.35)).square().mean(),
        net=span_error(pred - target),
        travel=span_error(pred.abs() - target.abs()),
        gain=F.smooth_l1_loss(score, marginal, beta=0.1),
    )
    return out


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
