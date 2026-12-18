"""One complete observation at the window end. No historical input at read time."""

import math

import torch
from torch import nn
from torch.nn import functional as F

N = 512
LENGTHS = (2, 4, 8, 16, 32, 64, 128, 256, 512)
CONTEXT = (1, 4, 16)
WEIGHT = (1.0, 0.12, 0.30, 0.18, 0.18, 0.12, 0.12, 0.35)
TRACE = 1 + sum((N - k + 1) / (N * k) for k in LENGTHS) / len(LENGTHS)


def basis():
    t = torch.arange(N, dtype=torch.float64) + 0.5
    mat = ((math.pi / N) * t[:, None] * torch.arange(64)).cos() / 16
    mat[:, 0] /= math.sqrt(2)
    return mat


def price(x):
    return torch.cat([x[..., :2].sum(-1, keepdim=True), x[..., :1], x[..., 2:]], -1)


def crop(x):
    a = x.clone()
    a[:, 0, 0] = 0
    return a


def visible(x, show):
    # Hide gap entering a hidden quote AND leaving it. The next body stays visible.
    prev = F.pad(show[:, :-1], (1, 0), value=False)
    gap = x[..., 0] * (prev & show)
    body, up, low = (x[..., 1:] * show[..., None]).unbind(-1)
    return torch.stack([gap, body, up, low, show.to(x.dtype)], -1)


def box(x, k):
    # x = [batch, time, fields]. All contiguous valid starts.
    prefix = F.pad(x.cumsum(1), (0, 0, 1, 0))
    return (prefix[:, k:] - prefix[:, :-k]) / k


def contexts(x, rolling):
    # Fixed phase compares two halves of each tile. Rolling averages exactly
    # the same left/right summaries over all possible tile origins, with zeros
    # outside the current window. No circular wrap or access to earlier bars.
    n = x.shape[1]
    parts = [x]
    for k in CONTEXT:
        size = 2 * k
        if rolling:
            pad = F.pad(x, (0, 0, size - 1, size - 1))
            means = box(pad, k)
            both = torch.cat([means[:, :-k], means[:, k:]], -1)
            z = box(both, size)
        else:
            half = x.reshape(len(x), n // size, 2, k, -1).mean(3)
            z = half.flatten(2).repeat_interleave(size, dim=1)
        parts.append(z)
    return torch.cat(parts, -1)


def legacy(err):
    y = err
    pieces = []
    for _ in LENGTHS:
        a, b = y[:, ::2], y[:, 1::2]
        pieces.append((a - b) / math.sqrt(2))
        y = (a + b) / math.sqrt(2)
    return torch.stack(
        [F.smooth_l1_loss(v, torch.zeros_like(v)) for v in pieces + [y]]
    ).mean()


def bounded(err):
    # Same average quadratic curvature as the old loss at zero. Common
    # denominator N, not N-k+1. A finite non-periodic window.
    p = F.pad(err.cumsum(1), (1, 0))
    smooth = sum(((p[:, k:] - p[:, :-k]) / k).square().sum() for k in LENGTHS)
    return (err.square().sum() + smooth / len(LENGTHS)) / (2 * err.numel() * TRACE)


def encoded(z):
    # FP16 is the storage contract only. Gradient of cast is straight through.
    return z.half().float()


def contrast(a, b):
    # No DC, no time-specific learned pair classifier and no price part.
    a, b = [F.normalize(t[:, 1:].flatten(1)) for t in (a, b)]
    score = a @ b.T / 0.16
    lab = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(score, lab) + F.cross_entropy(score.T, lab)) / 2


def blocks(y):
    return y.reshape(len(y), 16, 32).sum(2) / math.sqrt(32)


class Memory(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.register_buffer("q", basis().float())
        self.stem = nn.Linear(5 * (1 + 2 * len(CONTEXT)), width)
        self.mix = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )
        self.write = nn.Linear(width, 9)
        self.local = nn.Linear(9, 3)
        self.share = nn.Linear(8, 1)
        self.delta = nn.Linear(9, 4, bias=False)
        self.probe = nn.Linear(8, 1)

    def encode(self, x, show, rolling):
        features = contexts(visible(x, show), rolling)
        a = F.gelu(self.stem(features))
        y = self.write(a + 0.25 * self.mix(a))
        structure = self.q.T @ y[..., 1:]
        return encoded(torch.cat([y[..., 0], structure.flatten(1)], 1))

    def read(self, z):
        # Sole argument is the 1,024-number record. No skips from inputs or activations.
        d = z[:, :N, None]
        s = z[:, N:].reshape(-1, 64, 8)
        at = self.q @ s
        aux = self.local(torch.cat([d, at], -1))
        return torch.cat([d, aux], -1), s, at

    def objective(self, a, twin, show, rolling, frame, intervention=None):
        old, now, peer = crop(a[:, :-1]), crop(a[:, 1:]), crop(twin[:, 1:])
        full = torch.ones_like(show)
        z = self.encode(
            torch.cat([old, now, peer, now]),
            torch.cat([full, full, full, show]),
            rolling,
        )
        pred, s, at = self.read(z)
        _, live, other, blind = pred.chunk(4)
        prev_s, live_s, other_s, blind_s = s.chunk(4)
        src = torch.cat([now, peer])
        est = torch.cat([live, other])
        target = price(src)
        path = (bounded if frame else legacy)(est[..., 0] - target[..., 0])
        content = 0.6 * path + 0.4 * F.smooth_l1_loss(est[..., 1:], target[..., 1:])
        # Linear functional on the full difference, including all detail slots.
        dz = z.chunk(4)[1] - z.chunk(4)[0]
        small = torch.cat(
            [dz[:, :N].sum(1, keepdim=True), (live_s - prev_s)[:, 0] * math.sqrt(N)], 1
        )
        delta = F.smooth_l1_loss(
            self.delta(small), price(now).sum(1) - price(old).sum(1)
        )
        fill = F.smooth_l1_loss(blind[~show], price(now)[~show])
        sim = contrast(live_s, blind_s)
        u, v = blocks(est[..., 0]).chunk(2)
        p, q = blocks(target[..., 0]).chunk(2)
        private = F.smooth_l1_loss(u - v, p - q)
        temporal = torch.cat(at.chunk(4)[1:3])
        cross = F.mse_loss(blocks(self.share(temporal).squeeze(-1)), torch.cat([q, p]))
        matched = contrast(live_s, other_s)
        if intervention is not None:
            arm, left = intervention
            # The same masks apply to every history of the batch. A classifier
            # that sees only marks cannot identify an individual match.
            right = ~left
            group = self.encode(
                torch.cat([now, now, peer, peer]),
                torch.cat([left, right, left, right]),
                rolling,
            )
            a0, a1, b0, b1 = group[:, 512:].reshape(-1, 64, 8).chunk(4)
            if arm == "aligned":
                sim = contrast(a0, a0)
                matched = contrast(a0, b0)
            if arm in ("within", "disjoint", "stop"):
                sim = contrast(a0, a1)
            if arm in ("between", "disjoint", "stop"):
                matched = contrast(a0, b1)
        # Separate diagnostic, no update to the encoder.
        ranges = src[..., 1].abs() + src[..., 2] + src[..., 3]
        amp = self.probe(temporal.detach()).squeeze(-1)
        monitor = F.smooth_l1_loss(blocks(amp), blocks(ranges))
        return torch.stack(
            [content, delta, fill, sim, private, cross, matched, monitor]
        )
