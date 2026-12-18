"""One complete observation at the window end. No historical input at read time."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .identity import CFG

N = 512
LENGTHS = (2, 4, 8, 16, 32, 64, 128, 256, 512)
CONTEXT = (1, 4, 16)
WEIGHT = tuple(CFG["weights"])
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
    # Fixed local reduction. No CUDA floating point cumsum or wraparound.
    return x.unfold(1, k, 1).mean(-1)


@torch.no_grad()
def contexts(x):
    parts = [x]
    for k in CONTEXT:
        size = 2 * k
        pad = F.pad(x, (0, 0, size - 1, size - 1))
        means = box(pad, k)
        parts.append(box(torch.cat([means[:, :-k], means[:, k:]], -1), size))
    return torch.cat(parts, -1)


def quadratic():
    # H = I + mean_k A_k^T A_k. Each entry counts valid starts that
    # contain both indices. Construct once in double, apply in FP32.
    i = torch.arange(N)
    left = torch.minimum(i[:, None], i[None, :])
    right = torch.maximum(i[:, None], i[None, :])
    h = torch.eye(N, dtype=torch.float64)
    for k in LENGTHS:
        count = (left.clamp(max=N - k) - (right - k + 1).clamp(min=0) + 1).clamp(min=0)
        h.add_(count.double() / (k * k * len(LENGTHS)))
    return (h / TRACE).float()


def bounded(err, h):
    return ((err @ h) * err).mean() * 0.5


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
        self.register_buffer("h", quadratic())
        self.stem = nn.Linear(5 * (1 + 2 * len(CONTEXT)), width)
        self.mix = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )
        self.write = nn.Linear(width, 9)
        self.local = nn.Linear(9, 3)
        self.share = nn.Linear(8, 1)
        self.delta = nn.Linear(9, 4, bias=False)
        self.probe = nn.Linear(8, 1)

    def encode(self, x, show):
        return self.write_state(contexts(visible(x, show)))

    def write_state(self, features):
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

    def objective(self, batch, arm):
        # Same eight views, one encoder, one graph. Only these two
        # contrast pairs vary. stop has identical forward to disjoint.
        features, now, peer, show, target_delta = batch
        z = self.write_state(features)
        old, live, other, blind, a0, a1, b0, b1 = z.chunk(8)
        pred, _, at = self.read(torch.cat([live, other, blind]))
        est = pred[: 2 * len(now)]
        src = torch.cat([now, peer])
        target = price(src)
        content = 0.6 * bounded(
            est[..., 0] - target[..., 0], self.h
        ) + 0.4 * F.smooth_l1_loss(est[..., 1:], target[..., 1:])
        dz = live - old
        change = torch.cat(
            [dz[:, :N].sum(1, keepdim=True), dz[:, N : N + 8] * math.sqrt(N)], 1
        )
        delta = F.smooth_l1_loss(self.delta(change), target_delta)
        loss = F.smooth_l1_loss(pred[2 * len(now) :], price(now), reduction="none")
        fill = (loss * (~show)[..., None]).sum() / (4 * (~show).sum())
        u, v = blocks(est[..., 0]).chunk(2)
        p, q = blocks(target[..., 0]).chunk(2)
        private = F.smooth_l1_loss(u - v, p - q)
        temporal = at[: 2 * len(now)]
        cross = F.mse_loss(blocks(self.share(temporal).squeeze(-1)), torch.cat([q, p]))
        ranges = src[..., 1].abs() + src[..., 2] + src[..., 3]
        amp = self.probe(temporal.detach()).squeeze(-1)
        monitor = F.smooth_l1_loss(blocks(amp), blocks(ranges))
        choices = {
            "prior": (live, blind, other),
            "aligned": (a0, a0, b0),
            "disjoint": (a0, a1, b1),
            "stop": (a0, a1, b1),
        }
        left, same, paired = [a[:, N:].reshape(-1, 64, 8) for a in choices[arm]]
        sim = contrast(left, same)
        matched = contrast(left, paired)
        return torch.stack(
            [content, delta, fill, sim, private, cross, matched, monitor]
        )


def effective(terms, arm):
    if arm not in CFG["arms"]:
        raise ValueError("unknown arm")
    if arm != "stop":
        return terms
    return torch.stack([v.detach() if i in (3, 6) else v for i, v in enumerate(terms)])


@torch.no_grad()
def prepare(inputs):
    old, now, peer, show, left = inputs
    full = torch.ones_like(show)
    views = torch.cat([old, now, peer, now, now, now, peer, peer])
    shown = torch.cat([full, full, full, show, left, ~left, left, ~left])
    return (
        contexts(visible(views, shown)),
        now,
        peer,
        show,
        price(now).sum(1) - price(old).sum(1),
    )
