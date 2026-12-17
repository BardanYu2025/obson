"""All objectives are functions of exported states. No hidden-to-decoder connection."""

import torch
from torch import nn
from torch.nn import functional as F
from .memory import Encoder
from .stream import pair
import numpy as np


def samples(rng, batch, stress=False):
    left, right, _ = pair(rng, batch, stress)
    x = torch.from_numpy(
        np.stack([left[:, :512], left[:, 1:], right[:, 1:]], 0)
    ).float()
    x[:, :, 0, 0] = 0
    old, now, twin = x
    show = torch.from_numpy(
        (rng.integers(2, size=(batch, 64, 1)) == np.arange(8) // 4).reshape(batch, 512)
    )
    return old, now, twin, show


def truth(x):
    # First coordinate is the signed change in log close, all in log basis points.
    return torch.cat((x[..., :2].sum(-1, keepdim=True), x[..., :1], x[..., 2:]), -1)


def bands(x):
    # Equal weight per Haar scale, no duplicates. Orthogonal up to floating round-off.
    y = x
    out = []
    for _ in range(9):
        a, b = y[:, ::2], y[:, 1::2]
        out.append((a - b) * (0.5**0.5))
        y = (a + b) * (0.5**0.5)
    return out + [y]


def path(pred, y):
    return torch.stack(
        [F.smooth_l1_loss(a, b) for a, b in zip(bands(pred), bands(y), strict=True)]
    ).mean()


def shifted(pred, y):
    # All translations of each Haar filter on the zero-extended ERROR.
    # Sum over all placements, divide by N (not the padded length).
    # Equivalent to averaging the N/s decimated averages over s offsets.
    err = pred - y
    n = err.shape[1]
    total = err.sum(1)
    out = [F.smooth_l1_loss(total / (n**0.5), torch.zeros_like(total))]
    cs = F.pad(err.cumsum(1), (1, 0))
    for j in range(1, 10):
        s = 2**j
        # Start indices -(s-1)..(n-1). Clamp cumulative sums outside the window.
        x = torch.arange(1 - s, n, device=err.device)
        u = (
            2 * cs[:, (x + s // 2).clamp(0, n)]
            - cs[:, x.clamp(0, n)]
            - cs[:, (x + s).clamp(0, n)]
        ) / (s**0.5)
        out.append(
            F.smooth_l1_loss(u, torch.zeros_like(u), reduction="sum") / (len(err) * n)
        )
    return torch.stack(out).mean()


def contrast(a, b):
    score = F.normalize(a) @ F.normalize(b).T / 0.16
    ids = torch.arange(len(a))
    return (F.cross_entropy(score, ids) + F.cross_entropy(score.T, ids)) * 0.5


def chunks(x):
    return x.view(len(x), 16, 32).sum(-1) / (32**0.5)


def change(old, x):
    # At the next close the new first gap ceases to belong to the window.
    return (
        truth(x)[:, -1]
        - truth(old)[:, 0]
        - torch.cat((old[:, 1, :1], old[:, 1, :1], torch.zeros_like(old[:, 1, 2:])), -1)
    )


WEIGHTS = (1.0, 0.12, 0.30, 0.18, 0.18, 0.12, 0.12, 0.35)


def profile(x):
    v = x[..., 1].abs() + x[..., 2] + x[..., 3]
    return v.reshape(len(x), 16, 32).mean(-1)


def center(x):
    return x - x.mean(1, keepdim=True)


class Tasks(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        self.encoder = Encoder(**cfg)
        d = self.encoder.d
        self.own = nn.Linear(d, 512 * 4)
        self.delta = nn.Linear(d, 4, bias=False)
        self.aux = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 16))

        self.amplitude = nn.Linear(d, 16, bias=False)

        # The original weights are sampled before allocating the additional branch.
        self.edge = nn.Sequential(
            nn.Linear(7, d), nn.GELU(), nn.Linear(d, d, bias=False)
        )
        nn.init.zeros_(self.edge[-1].weight)

    def encode(self, x, mode, shown=None, stream=False):
        return self.encoder(x, self.edge, mode, shown, stream)

    def decode(self, z):
        return self.own(z).view(len(z), 512, 4)

    def forward(self, items, mode):
        old, x, twin, mask = items
        full = torch.ones_like(mask)
        h = self.encode(
            torch.cat((old, x, twin, x)), mode, torch.cat((full, full, full, mask))
        )
        return self.loss_from_states(items, h, mode)

    def loss_from_states(self, items, h, mode):
        old, x, twin, mask = items
        loss_fn = shifted if mode in ("shift", "both") else path
        a, b, c, p = h.chunk(4)
        y = truth(torch.cat((x, twin)))
        pred = self.decode(torch.cat((b, c)))
        content = 0.6 * loss_fn(pred[..., 0], y[..., 0]) + 0.4 * F.smooth_l1_loss(
            pred[..., 1:], y[..., 1:]
        )
        delta = F.smooth_l1_loss(self.delta(b - a), change(old, x))
        hidden = ~mask
        # Right after an omitted bar, the jump is missing too. Do not supervise partially hidden boundaries as visible.
        fill = F.smooth_l1_loss(self.decode(p)[hidden], truth(x)[hidden])
        sim = contrast(b, p)
        # Relative information private to the two simultaneous observations.
        u, v = chunks(pred[..., 0]).chunk(2)
        y1, y2 = chunks(y[..., 0]).chunk(2)
        private = F.smooth_l1_loss(u - v, y1 - y2)
        shared = 0.5 * (F.mse_loss(self.aux(b), y2) + F.mse_loss(self.aux(c), y1))
        state = torch.cat([b, c])
        amp = self.amplitude(state.detach())
        target = profile(torch.cat([x, twin]))
        dot = F.cosine_similarity(center(amp), center(target))
        shape = torch.where(center(target).norm(dim=1) > 1.0e-7, 1 - dot, 0.0).mean()
        return torch.stack(
            (content, delta, fill, sim, private, shared, contrast(b, c), shape)
        )
