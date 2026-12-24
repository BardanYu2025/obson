"""A learned price plane and an oriented, interval-weighted write."""

import torch
import torch.nn.functional as F
from torch import nn

from .net import legal, rotate


def rows(z):
    n = int(z[0, 0])
    assert z.ndim == 2 and z.size(1) == 4096 and (z[:, 0] == n).all() and 1 <= n <= 512
    return z[:, 8 : n * 8].reshape(len(z), n - 1, 8)


def affine(a, w):
    return F.pad(a, (0, 1), value=1.0) @ w


def calibrate(z, x):
    def fit(a, y):
        return torch.linalg.lstsq(
            F.pad(a.double(), (0, 1), value=1.0), y.double(), driver="gelsd"
        ).solution

    y = x.double() / z[:, 2:3, None].double()
    d = fit(rows(z).flatten(0, 1), y[:, 1:].flatten(0, 1))
    first = fit(z[:, 3:8], y[:, 0, 1:])
    assert torch.linalg.matrix_rank(d[:8]) == 4
    null = torch.linalg.qr(d[:8], mode="complete").Q[:, 4:]
    # Uncentred second moment of within-candle contrasts. No ordered pairs used.
    v = y[:, 1:].flatten(0, 1)
    v = v - v.mean(-1, keepdim=True)
    basis = torch.linalg.eigh(v.T @ v).eigenvectors[:, -2:]
    return {
        k: a.float() for k, a in dict(d=d, first=first, null=null, basis=basis).items()
    }


def quote(z, w):
    first = F.pad(affine(z[:, 3:8], w["first"]), (1, 0))
    return torch.cat([first[:, None], affine(rows(z), w["d"])], 1)


def decode(z, w):
    return legal(quote(z, w) * z[:, 2:3, None])


class Choice(nn.Module):
    def __init__(self, joint):
        super().__init__()
        self.joint = joint
        self.local = nn.Linear(8, 2, bias=False)
        self.proj = nn.Linear(8, 8, bias=False)
        self.time = nn.Parameter(torch.zeros(4))
        self.price = nn.Parameter(torch.zeros(4))

    def forward(self, r, c):
        # Same computation for the factorized ablation, with zero coefficient.
        a, b = self.local(r).unbind(2)
        t = torch.arange(r.size(1))[None, :, None] / max(1, r.size(1) - 1)
        u = rotate(self.proj(r).tanh(), t * self.time + c[:, :, None] * self.price)
        s = u @ u.transpose(1, 2)
        last = s[:, -1:, :]
        d = last - last.transpose(1, 2) - s.diagonal(dim1=1, dim2=2)[:, None, :] + s
        logits = a[:, :, None] + b[:, None, :] + self.joint * d / (8**0.5)
        return logits.flatten(1).softmax(1).view_as(logits)


def span(pi):
    # For each t use only pairs with i<t<j, and the reverse. No cubic tensor.
    def above(p):
        partial = p.cumsum(1).flip(2).cumsum(2).flip(2)
        return F.pad(partial.diagonal(offset=2, dim1=1, dim2=2), (1, 1))

    if pi.size(1) < 3:
        return pi.new_zeros(len(pi), pi.size(1), 2)
    return torch.stack([above(pi), above(pi.transpose(1, 2))], 2)


def gates(pi, mode):
    if mode == "E":
        return torch.stack([pi.sum(2), pi.sum(1)], 2)
    direct = span(pi)
    return direct.mean(-1, keepdim=True).expand_as(direct) if mode == "U" else direct


def write(z, w, g):
    # The first slot remains unchanged. Write into the kernel of the *new* linear decoder.
    r = rows(z)
    q = affine(r, w["d"])
    val = (q - q.mean(-1, keepdim=True)) @ w["basis"]
    mark = (g[:, :, :, None] * val[:, :, None, :]).flatten(2)
    u = w["null"]
    result = z.clone()
    result[:, 8 : 8 + 8 * r.size(1)] = (r + (mark - r @ u) @ u.T).flatten(1)
    return result


def indices(y):
    i = y[:, :, 1].argmax(1)
    j = y[:, :, 2].argmin(1)
    return i, j


def binary(y):
    i, j = indices(y)
    t = torch.arange(y.size(1))[None, :]
    a, b = i[:, None], j[:, None]
    return torch.stack([((a < t) & (t < b)), ((b < t) & (t < a))], 2).float()


def answers(y):
    # Independent of span implementation. Only labels / explicit arithmetic baseline.
    sign = binary(y)
    h = sign[:, :, 0] - sign[:, :, 1]
    return torch.stack(
        [
            (h * (y[:, :, 1] - y[:, :, 2])).sum(1),
            (h * (y[:, :, 3] - y[:, :, 0])).sum(1),
        ],
        1,
    )


def summarize(z):
    # An affine observation of the independent vector. No decoded prices, addresses, or rerouting.
    return rows(z).double().sum(1)
