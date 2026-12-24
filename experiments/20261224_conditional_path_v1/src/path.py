"""Read a single stored state. No interaction with the input tape or the frozen model."""

import torch
from torch import nn
import torch.nn.functional as F
from .identity import CFG
from .net import rotate


def rows(z):
    assert z.dtype == torch.float32 and z.ndim == 2 and z.shape[1] == 4096
    n = int(z[0, 0])
    assert n >= 6 and n <= 512 and (z[:, 0] == n).all()
    # Exclude the nonuniform first slot. Zero-based indices below start at real bar 2.
    return z[:, 8 : n * 8].reshape(len(z), n - 1, 8)


def fit_quotes(z, x):
    a = rows(z).double().flatten(0, 1)
    y = (x[:, 1:].double() / z[:, 2:3, None].double()).flatten(0, 1)
    return torch.linalg.lstsq(
        F.pad(a, (0, 1), value=1.0), y, driver="gelsd"
    ).solution.float()


def quote(r, w):
    return F.pad(r, (0, 1), value=1.0) @ w


def questions(x):
    # In the common time index of rows(z). Restrict both choices to the closed past.
    u = x[:, 1:]
    i = torch.stack((u[:, :-2, 1].argmax(1), u[:, :-2, 2].argmin(1)), 1)
    c = u[:, :, 3]
    mid = (c.gather(1, i) + c[:, -1:]) / 2
    score = (c[:, None, :-1] - mid[:, :, None]).abs()
    valid = torch.arange(score.size(-1))[None, None, :] > i[:, :, None]
    k = score.masked_fill(~valid, torch.inf).argmin(2)
    return i, k


def payload(u, i, k):
    # Current quantities follow a historical address, never a future target.
    return (u[:, :, 3].gather(1, i + 1), (u[:, :, 3] - u[:, :, 0]).gather(1, k + 1))


def four_point(u, base):
    # Candidate i=0..l-3, interior k=1..l-2, endpoint n=l-1. Reuse one Gram matrix.
    S = u @ u.transpose(1, 2)
    last = S[:, -1:, 1:-1]
    ref_end = S[:, :-2, -1:]
    ref_mid = S[:, :-2, 1:-1]
    if base:
        ref_end = S[:, -1:, -1:]
        ref_mid = last
    return (
        last - ref_end - S.diagonal(dim1=1, dim2=2)[:, None, 1:-1] + ref_mid
    ).expand(-1, u.shape[1] - 2, -1)


class Reader(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in CFG["variants"]
        self.mode = mode
        self.anchor = nn.Linear(8, 2, bias=False)
        self.proj = nn.Linear(8, 8, bias=False)
        self.time = nn.Parameter(torch.zeros(4))
        self.price = nn.Parameter(torch.zeros(4))

    def scores(self, r, v):
        anchor = self.anchor(r[:, :-2]).transpose(1, 2)
        t = torch.arange(r.size(1))[None, :, None] / (r.size(1) - 1)
        phi = t * self.time * (self.mode in "TEGL") + v[:, :, 3:4] * self.price * (
            self.mode in "VEGL"
        )
        u = rotate(self.proj(r), phi)
        score = four_point(u, self.mode == "E")
        # The j-th column refers to position k=j+1. Allowed iff j>=i.
        allowed = torch.ones(score.size(1), score.size(2), dtype=torch.bool).triu()
        return anchor, score.masked_fill(~allowed, -torch.inf)

    def forward(self, z, w):
        r = rows(z)
        v = quote(r, w)
        a, d = self.scores(r, v)
        i = a.argmax(2)
        k = d.argmax(2).gather(1, i) + 1
        p = a.softmax(2)
        q = d.softmax(2)
        marginal = p @ q
        first = (p @ v[:, 1:-1, 3:4]).squeeze(2)
        body = v[:, :, 3] - v[:, :, 0]
        second = (marginal @ body[:, 2:, None]).squeeze(2)
        return dict(
            a=a,
            d=d,
            i=i,
            k=k,
            hard=payload(v, i, k),
            soft=(first, second),
            marginal=marginal,
        )


def loss(f, x, z, mode):
    i, k = questions(x)
    if mode == "L":
        # The loss uses only two price targets for each side. No location feedback.
        y = payload(x[:, 1:], i, k)
        return sum((p - t / z[:, 2:3]).abs().mean() for p, t in zip(f["soft"], y)) * 0.5
    # Joint log likelihood evaluated AFTER predicting scores at all addresses.
    d = f["d"][torch.arange(len(i))[:, None], i]
    return 0.5 * (
        F.cross_entropy(f["a"].flatten(0, 1), i.flatten())
        + F.cross_entropy(d.flatten(0, 1), (k - 1).flatten())
    )
