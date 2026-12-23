"""Finite synthetic instance of the single-vector architecture. No external price channel."""

import math
import torch as t
from torch import nn
from torch.nn import functional as F


def rot(x, a):
    p, q = x.chunk(2, dim=-1)
    s, c = a.sin(), a.cos()
    return t.cat((p * c - q * s, p * s + q * c), -1)


def ff(d):
    return nn.Sequential(
        nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
    )


def masked(s, ok):
    a = F.softmax(s.masked_fill(~ok, -1e6), -1)
    return a * ok


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.value = nn.Linear(d, d)
        self.pos = nn.Parameter(t.rand(d // 2) * math.pi)
        self.price = nn.Parameter(t.randn(d // 2) * 0.25)
        self.out = nn.Linear(d, d)
        self.ff = ff(d)

    def sv(self, x, c):
        i = t.arange(x.size(1), device=x.device)
        theta = i[:, None] * self.pos + c[:, :, None] * self.price
        q, k = self.qk(x).chunk(2, -1)
        return rot(q, theta) @ rot(k, theta).transpose(-1, -2) / math.sqrt(
            q.size(-1)
        ), self.value(x)

    def forward(self, x, c, ok):
        s, v = self.sv(x, c)
        h = x + self.out(masked(s, ok) @ v)
        return h + self.ff(h)


class Encoder(nn.Module):
    def __init__(self, n, d, D):
        super().__init__()
        self.up = nn.Linear(4, d)
        self.f = ff(d)
        self.attn = Attention(d)
        self.path = Attention(d)
        self.write = nn.Linear(d, D)
        self.freq = nn.Parameter(t.rand(D // 2) * math.pi * 2)
        i = t.arange(n)
        self.register_buffer("lags", i[:, None] - i)
        self.register_buffer(
            "inside",
            (i[:, None, None] > i[None, None, :])
            & (i[None, None, :] > i[None, :, None]),
        )

    def forward(self, x, anchor, all_rows=True):
        b = self.up(x)
        c = x[:, :, 1]
        m = x.size(1)
        lag = self.lags[:m, :m]
        h = self.attn(b + self.f(b), c, lag >= 0)
        s, val = self.path.sv(h, c)
        end = s if all_rows else s[:, -1:]
        mid = s.diagonal(dim1=-2, dim2=-1)
        # batch, terminal n, remembered i, intermediate m
        logits = (
            end[:, :, None, :]
            - end[:, :, :, None]
            - mid[:, None, None, :]
            + s.transpose(1, 2)[:, None, :, :]
        )
        inside = self.inside[:m, :m, :m]
        if not all_rows:
            inside, lag = inside[-1:], lag[-1:]
        w = masked(logits, inside)
        y = h[:, None, :, :] + self.path.out(w @ val[:, None, :, :])
        y = y + self.path.ff(y)
        records = (
            rot(self.write(y), lag[:, :, None] * self.freq) * (lag >= 0)[:, :, None]
        )
        return F.normalize(records.sum(2), dim=-1) * anchor[:, None, None]


class Decoder(nn.Module):
    def __init__(self, n, d, D):
        super().__init__()
        self.n = n
        self.freq = nn.Parameter(t.rand(D // 2) * math.pi * 2)
        self.project = nn.Linear(D, d, bias=False)
        self.summary = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 2))
        self.attn = Attention(d)
        self.level = nn.Linear(d, 1)
        self.out = nn.Linear(d, 4)
        self.register_buffer("age", t.arange(n))

    def forward(self, z):
        v = F.normalize(z, dim=-1)
        r = self.project(rot(v[:, None, :], self.age[:, None] * self.freq)) * math.sqrt(
            v.size(1)
        )
        j = self.age[None, :, None].expand(len(r), -1, -1) / self.n
        score, scale = self.summary(t.cat([r, j], 2)).unbind(2)
        last = score.argmax(1)
        g = F.softplus(scale.gather(1, last[:, None])) + 0.01
        ok = self.age <= last[:, None]
        # Both passes have identical candidate inputs. Only attention visibility differs.
        x = (r / g[:, :, None]).flip(1)
        both = t.cat([x, x], 0)
        keep = t.cat([ok.flip(1), t.ones_like(ok)], 0)
        r = self.attn(both, self.level(both).squeeze(-1), keep[:, None, :])
        op, c, u, l = self.out(r.flip(1)).unbind(2)
        # Log quote units are relative to the recovered anchor.
        prices = t.stack(
            [op, t.maximum(op, c) + F.softplus(u), t.minimum(op, c) - F.softplus(l), c],
            2,
        )
        return score, ok, *prices.chunk(2, dim=0)


def loss(result, quote, anchors, saved):
    score, ok, hard, backup = result
    N = quote.size(1)
    i = t.arange(N)
    ages = i[:, None] - i
    rows = i.expand(len(quote), -1).reshape(-1)
    valid = ages >= 0

    # Decoder receives no n. n and i are used after return for scoring.
    def align(x):
        x = x.reshape(len(quote), N, N, -1)
        return x[:, i[:, None], ages.clamp_min(0)]

    scale = t.log(saved.norm(dim=-1) / anchors[:, None]) * 1e4

    def error(pred):
        return align(pred) + scale[:, :, None, None] - quote[:, None, :, :]

    eh, eb = error(hard), error(backup)
    mask = align(ok.unsqueeze(-1))[..., 0]

    def term(a, b, m):
        return t.where(m, a.abs() / (1 + a.abs()), 1 + b.abs() / (1 + b.abs()))

    terms = term(eh, eb, mask[..., None]).sum(-1)
    dx = term(
        eh[..., 3].diff(dim=2), eb[..., 3].diff(dim=2), mask[:, :, 1:] & mask[:, :, :-1]
    )
    terms = (terms + F.pad(dx, (1, 0))) / (4 + (i > 0).float())
    w = valid * (1 / (i[:, None] + 1) + 1 / (N - i)) / (2 * N)
    return (w * terms).sum((1, 2)).mean(), F.cross_entropy(score, rows)
