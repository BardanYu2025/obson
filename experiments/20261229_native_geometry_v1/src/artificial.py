"""Frozen synthetic input, price scores and original invertible layers."""

import torch
from torch import nn
from model import CONTENT, N


def walk(size, seed):
    g = torch.Generator().manual_seed(seed)

    def r(low, high):
        return torch.randint(low, high + 1, (size, N), generator=g)

    drift = torch.randint(-1, 2, (size, 8), generator=g).repeat_interleave(4, 1)
    body = r(-2, 2) + drift
    gap = r(-2, 2) * (r(0, 7) == 0)
    gap[:, 0] = 0
    c = (gap + body).cumsum(1)
    o = c - body
    h = torch.maximum(o, c) + r(0, 4)
    low = torch.minimum(o, c) - r(0, 4)
    return torch.stack([o, h, low, c], -1).float()


K = 1 / 3


def chart(t):
    return t + K * t * (t / ((t.square() + 1).sqrt() + 1))


def inv(y):
    w = y + K
    a = K * (w.square() + 1 - K * K).sqrt()
    return torch.where(
        w >= 0, y * ((y + 2 * K) / torch.where(w >= 0, w + a, 1)), (w - a) / (1 - K * K)
    )


def orth(w):
    q, r = torch.linalg.qr(w)
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


class Axis(nn.Module):
    def __init__(self, n=CONTENT):
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(nn.init.orthogonal_(torch.empty(n, n))) for _ in range(2)]
        )
        self.bias = nn.Parameter(torch.zeros(2, n))

    def matrices(self):
        return [(orth(w), b) for w, b in zip(self.weights, self.bias, strict=True)]

    @staticmethod
    def write(x, mats, linear=False):
        for q, b in mats:
            x = x @ q
            if not linear:
                x = chart(x - b) - chart(-b)
        return x

    @staticmethod
    def restore(z, mats, linear=False):
        for q, b in reversed(mats):
            if not linear:
                z = inv(z + chart(-b)) + b
            z = z @ q.T
        return z

    def forward(self, x):
        return self.write(x, self.matrices())


def stats(x):
    return [float(x.mean()), float(x[:, :8].mean()), float(x[:, -8:].mean())]


def turns(v):
    d = torch.sign(v[:, 1:, 3] - v[:, :-1, 3])
    return d[:, :-1] * (d[:, :-1] * d[:, 1:] < 0)


def score_price(y, q):
    err = (y - q).abs()
    ok = err.amax(2) < 0.5
    a, b = turns(q), turns(y.round())
    mask = a != 0
    return dict(
        mae=stats(err),
        joint=stats(ok.float()),
        exact_windows=float(ok.all(1).float().mean()),
        worst=float(ok.float().mean(0).min()),
        recall=float((a[mask] == b[mask]).float().mean()),
        false=float((b[~mask] != 0).float().mean()),
    )
