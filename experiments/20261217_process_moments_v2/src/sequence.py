"""Single 512x4 reversible record. No absolute slot ID or block reduction."""

import torch
from torch import nn
from torch.nn import functional as F


def rotate(x, trig):
    a, b = x[..., ::2], x[..., 1::2]
    c, s = trig.unbind(-1)
    return torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)


class Layer(nn.Module):
    def __init__(self, d, heads, index):
        super().__init__()
        self.heads = heads
        self.w = d // heads
        assert d == self.w * heads and self.w % 2 == 0
        self.gap = 0 if index % 2 else 4 ** (index // 2)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(3 * d, d) if self.gap else nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d)
        )
        pos = torch.arange(512, dtype=torch.double)[:, None]
        angle = pos * 10000.0 ** (
            -torch.arange(0, self.w, 2, dtype=torch.double) / self.w
        )
        self.register_buffer("trig", torch.stack((angle.cos(), angle.sin()), -1))

    def forward(self, x):
        h = self.norm(x)
        k = self.gap
        if k:
            pad = torch.zeros_like(h[:, :k])
            left = torch.cat((pad, h[:, :-k]), 1)
            right = torch.cat((h[:, k:], pad), 1)
            v = F.gelu(self.proj(torch.cat((left, h, right), -1)))
        else:
            q, k, v = (
                self.proj(h)
                .view(len(h), 512, 3, self.heads, self.w)
                .permute(2, 0, 3, 1, 4)
            )
            v = F.scaled_dot_product_attention(
                rotate(q, self.trig), rotate(k, self.trig), v
            )
            v = v.transpose(1, 2).reshape_as(h)
        x = x + self.out(v)
        return x + self.ff(x)


class Stack(nn.Module):
    def __init__(self, n, m, d, heads, depth):
        super().__init__()
        self.proj = nn.Linear(n, d)
        self.body = nn.Sequential(*(Layer(d, heads, i) for i in range(depth)))
        self.read = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, m))

    def forward(self, x, order, undo):
        x = self.proj(x.index_select(1, order))
        return self.read(self.body(x)).index_select(1, undo)


def scan(h, eta):
    # Prefix composition of affine maps s_t=h_t-eta_t*s_(t-1).
    a, b = -eta, h
    for j in range(9):
        k = 2**j
        b = torch.cat((b[:, :k], b[:, k:] + a[:, k:] * b[:, :-k]), 1)
        a = torch.cat((a[:, :k], a[:, k:] * a[:, :-k]), 1)
    return b


class Sequence(nn.Module):
    def __init__(self, d=24, heads=1, depth=2, shuffle=False):
        super().__init__()
        self.f = Stack(2, 2, d, heads, depth)
        self.g = Stack(3, 1, d, heads, depth)
        self.correction = nn.Linear(3, 1)
        with torch.no_grad():
            self.correction.weight.mul_(0.1)
            self.correction.bias.fill_(0.20)
        order = (
            torch.randperm(512, generator=torch.Generator().manual_seed(91872))
            if shuffle
            else torch.arange(512)
        )
        self.register_buffer("order", order)
        self.register_buffer("undo", order.argsort())
        self.double()

    def eta(self, m):
        return 0.25 * torch.tanh(self.correction(m)).squeeze(-1)

    def forward(self, x):
        if x.shape[1:] != (512, 4) or x.dtype != torch.double:
            raise ValueError("full FP64 record required")
        gap, body = x[..., 0], x[..., 1]
        r = gap + body
        s = r.cumsum(1)
        t = r.asinh().unsqueeze(-1)
        b = gap.asinh().unsqueeze(-1)
        w = x[..., 2:].asinh() + self.f(torch.cat((t, b), -1), self.order, self.undo)
        a = b + self.g(torch.cat((t, w), -1), self.order, self.undo)
        m = torch.cat((w, a), -1)
        h = s + self.eta(m) * torch.cat((torch.zeros_like(s[:, :1]), s[:, :-1]), 1)
        return torch.cat((h.unsqueeze(-1), m), -1)

    def inverse(self, z):
        h, m = z[..., 0], z[..., 1:]
        w, a = m[..., :2], m[..., 2:]
        s = scan(h, self.eta(m))
        r = torch.cat((s[:, :1], s[:, 1:] - s[:, :-1]), 1)
        t = r.asinh().unsqueeze(-1)
        b = a - self.g(torch.cat((t, w), -1), self.order, self.undo)
        y = w - self.f(torch.cat((t, b), -1), self.order, self.undo)
        return torch.cat((b.sinh(), r.unsqueeze(-1) - b.sinh(), y.sinh()), -1)


def path(v):
    z = v.unfold(1, 16, 1)
    return torch.asinh(z - z.mean(-1, keepdim=True))


def views(x, choice):
    keep = (choice[:, None] == torch.arange(8)[None, :] // 4).flatten()
    slot = x.clone()
    slot[:, ::4, 0] = 0
    return (
        slot.masked_fill(~keep[None, :, None], 0.0),
        slot.masked_fill(keep[None, :, None], 0.0),
        keep,
    )


def unit(v):
    return F.normalize(v.flatten(1), dim=-1)


def process(m, spread=False, keep=None, paired=None):
    # Moving, overlapping summaries. No labels, no group IDs and no fixed origins.
    values = []
    for k in (8, 32, 64):
        parts = m.unfold(1, k, 4)
        if spread:
            support = keep if paired is None else paired
            if support is not None:
                n = support.unfold(0, k, 4).sum(-1)
                shared = (n >= 2) & (n <= k - 2)
                if not bool(shared.any()):
                    raise ValueError("no common paired windows")
                parts = parts[:, shared]
            if keep is not None:
                valid = keep.unfold(0, k, 4)[shared][None, :, None, :]
                # Population dispersion of the visible rows, no hidden answers.
                count = valid.sum(-1, keepdim=True)
                mu = (parts * valid).sum(-1, keepdim=True) / count
                v = (
                    ((parts - mu).square() * valid).sum(-1) / count.squeeze(-1) + 1.0e-6
                ).sqrt()
            else:
                v = (parts.var(-1, correction=0) + 1.0e-6).sqrt()
        else:
            v = parts.mean(-1)
        v = v - v.mean(1, keepdim=True)
        values.append(v / (0.001 + v.square().mean(1, keepdim=True)).sqrt())
    return values


def identity(x, y):
    s = unit(x) @ unit(y).T / 0.12
    target = torch.arange(len(x))
    return (F.cross_entropy(s, target) + F.cross_entropy(s.T, target)) * 0.5


def lag(x, y):
    scores = torch.stack(
        [(unit(x) * unit(y.roll(i, 1))).sum(1) for i in [0, 6, 15, 32, 49, 62]], 1
    )
    return -F.log_softmax(scores / 0.12, 1)[:, 0].mean()


WEIGHTS = (0.10, 0.20, 0.45, 0.3, 0.5, 1.0, 1.0)


class Learner(nn.Module):
    def __init__(self, with_spread=False, **kwargs):
        super().__init__()
        self.with_spread = with_spread
        self.memory = Sequence(**kwargs)
        self.delta = nn.Linear(4, 4, bias=False).double()
        self.fill = nn.Linear(3, 4).double()

    def losses(self, old, x, choice, noise):
        a, b, keep = views(x, choice)
        prev, z, za, zb = self.memory(torch.cat((old, x, a, b))).chunk(4)
        # Only signed process channels enter the blind reconstruction and contrast losses.
        m = z[..., 1:]
        p, q = za[..., 1:], zb[..., 1:]
        target = path((x[..., 0] + x[..., 1]).cumsum(1))
        clean = F.smooth_l1_loss(path(z[..., 0]), target)
        perturbed = self.memory.inverse(z + 0.01 * noise)
        denoise = F.smooth_l1_loss(perturbed.asinh(), x.asinh()) / 0.001
        delta = F.smooth_l1_loss(
            self.delta((z - prev).asinh()), x.asinh() - old.asinh()
        )

        def mask(v, obs):
            guess = self.fill(v)
            miss = ~obs[None, :, None]
            gap = (torch.arange(512) % 4 == 0)[None, :, None]
            lost = miss.expand_as(x).clone()
            lost[..., :1] |= gap
            field = (
                (F.smooth_l1_loss(guess, x.asinh(), reduction="none") * lost).sum()
                / lost.sum()
                / len(x)
            )
            # Contextual path through the inferred bars. No hidden price in the input.
            full = torch.where(lost, guess.sinh(), x)
            shape = F.smooth_l1_loss(path(full[..., :2].sum(-1).cumsum(1)), target)
            return (field + shape) * 0.5

        blind = (mask(p, keep) + mask(q, ~keep)) * 0.5
        orig, left, right = process(m), process(p), process(q)
        if self.with_spread:
            orig += process(m, True, paired=keep)
            left += process(p, True, keep)
            right += process(q, True, ~keep)
        align = 1 - sum(
            ((unit(i) + unit(j)) * unit(v)).sum(1).mean() * 0.5
            for v, i, j in zip(orig, left, right)
        ) / len(orig)
        delay = sum((lag(i, j) + lag(j, i)) * 0.5 for i, j in zip(left, right)) / len(
            orig
        )
        pair = sum(identity(i, j) for i, j in zip(left, right)) / len(orig)
        return torch.stack([denoise, delta, blind, align, delay, pair, clean])
