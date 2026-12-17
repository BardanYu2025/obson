"""All objectives are functions of exported states. No hidden-to-decoder connection."""

import torch
from torch import nn
from torch.nn import functional as F
from .memory import Encoder
from .stream import pair
import numpy as np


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


def contrast(a, b):
    score = F.normalize(a) @ F.normalize(b).T / 0.16
    ids = torch.arange(len(a))
    return (F.cross_entropy(score, ids) + F.cross_entropy(score.T, ids)) * 0.5


WEIGHTS = (1.0, 0.12, 0.30, 0.18, 0.18, 0.12, 0.12, 0.35)


def sample(rng, batch, step):
    # An ordered pair of simultaneous contracts. No generated latent labels.
    a, b, _ = pair(rng, batch)
    mask = rng.integers(2, size=(batch, 64, 1)) == np.arange(8) // 4
    # Mix several anchors. Otherwise the largest full-window capacity could go untested in learning.
    length = (
        449
        if step % 64 == 1
        else (512 if step % 4 == 0 else int(rng.integers(64, 512)))
    )
    return (
        torch.from_numpy(a).float(),
        torch.from_numpy(b).float(),
        torch.from_numpy(mask.reshape(batch, 512)),
        length,
    )


def crop(x):
    y = x.clone()
    y[:, 0, 0] = 0
    return y


def views(items, mode):
    a, b, show, n = items
    if mode == "fixed":
        n = 512
        old = crop(a[:, :512])
    else:
        old = crop(a[:, :512]) if n == 449 else crop(a[:, -n:-1])
    now = crop(a[:, -n:])
    peer = crop(b[:, -n:])
    return old, now, peer, show[:, -n:]


def place(x, left, shown=None):
    n = x.shape[1]
    start = 0 if left else 512 - n
    if not 1 <= n <= 512:
        raise ValueError("length")
    pad = (start, 512 - n - start)
    exists = F.pad(torch.ones_like(x[:, :, 0], dtype=torch.bool), pad)
    vis = exists if shown is None else F.pad(shown, pad)
    return F.pad(x, (0, 0, *pad)), vis, exists


def width(mode, d):
    return d // 4 if mode == "narrow" else d


class Tasks(nn.Module):
    def __init__(self, d=96, heads=6):
        super().__init__()
        self.encoder = Encoder(d, heads)
        self.own = nn.Linear(d, 2048)
        self.delta = nn.Linear(d, 4, bias=False)
        self.aux = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 16))
        self.amplitude = nn.Linear(d, 16, bias=False)
        gen = torch.Generator().manual_seed(1181)
        Q = torch.linalg.qr(
            torch.randn(d, d, generator=gen, dtype=torch.double)
        ).Q.float()
        self.register_buffer("Q", Q)

    def basis(self, mode):
        return self.Q[:, : width(mode, self.encoder.d)]

    def code(self, triple, mode):
        u = self.basis(mode)
        return self.encoder(*triple) @ u * (u.shape[0] / u.shape[1]) ** 0.5

    def encode(self, x, mode, left):
        return self.code(place(crop(x), left), mode)

    def decode(self, z, mode):
        return self.own(z @ self.basis(mode).T).view(len(z), 512, 4)

    def forward(self, items, mode):
        old, x, twin, shown = views(items, mode)
        left = mode in ("left", "narrow")
        triples = [place(xx, left) for xx in (old, x, twin)] + [place(x, left, shown)]
        z = self.code(tuple(torch.cat(v) for v in zip(*triples, strict=True)), mode)
        a, b, c, p = (z @ self.basis(mode).T).chunk(4)
        N = x.size(1)
        start = 0 if left else 512 - N
        # Both arms align price targets to the visible history's own beginning.
        obs = torch.cat([x, twin])
        y = truth(obs)
        pred = self.own(torch.cat([b, c, p])).view(-1, 512, 4)[:, start : start + N]
        filled = pred[len(y) :]
        pred = pred[: len(y)]
        err = F.pad(pred[..., 0] - y[..., 0], (0, 512 - N))
        signed = path(err, torch.zeros_like(err)) * (512 / N)
        content = 0.6 * signed + 0.4 * F.smooth_l1_loss(pred[..., 1:], y[..., 1:])
        delta = F.smooth_l1_loss(self.delta(b - a), truth(x).sum(1) - truth(old).sum(1))
        fill = F.smooth_l1_loss(filled[~shown], truth(x)[~shown])

        bins = (N + 31) // 32

        def chunks(t):
            n = torch.arange(bins, device=t.device)
            length = (N - 32 * n).clamp(max=32).to(t)
            return (
                F.pad(t, (0, 32 * bins - N)).reshape(len(t), bins, 32).sum(2)
                / length.sqrt()
            )

        u, v = chunks(pred[..., 0]).chunk(2)
        u0, v0 = chunks(y[..., 0]).chunk(2)
        private = F.smooth_l1_loss(u - v, u0 - v0)
        shared = 0.5 * (
            F.mse_loss(self.aux(b)[:, :bins], v0)
            + F.mse_loss(self.aux(c)[:, :bins], u0)
        )

        def centered(t):
            return t - t.mean(1, keepdim=True)

        amp = self.amplitude(torch.cat([b, c]).detach())[:, :bins]
        target = chunks(obs[..., 1].abs() + obs[..., 2] + obs[..., 3])
        diag = (1 - F.cosine_similarity(centered(amp), centered(target))).mean()
        return torch.stack(
            (
                content,
                delta,
                fill,
                contrast(b, p),
                private,
                shared,
                contrast(b, c),
                diag,
            )
        )
