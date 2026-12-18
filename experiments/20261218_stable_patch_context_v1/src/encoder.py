"""Purely synthetic check. No market imports or learned checkpoint inputs."""

import torch
from torch import nn


def layout(n, phase):
    # Same compute shape for both arms even if the last block is empty.
    m = (n + 14) // 8
    i = torch.arange(8 * m)[None, :] - phase[:, None]
    inside = (i >= 0) & (i < n)
    return i.clamp(0, n - 1), inside


def pack(values, hide, phase):
    b, n, _ = values.shape
    i, inside = layout(n, phase)
    r = torch.arange(b)[:, None]
    observed = inside & ~hide[r, i]
    x = values[r, i].masked_fill(~observed[..., None], 0.0)
    patch = torch.cat([x, observed[..., None]], -1).reshape(b, -1, 40)

    def fold(a):
        return a.view(b, -1, 8).sum(-1)

    count = fold(observed)
    # Completely empty or hidden patches have no price and cannot be attended to.
    return (
        patch,
        fold(i * observed) / count.clamp_min(1),
        fold(x[..., 3]) / count.clamp_min(1),
        count > 0,
    )


def rotate(x, pos):
    d = x.shape[-1]
    angle = pos[:, None, :, None] * 10000.0 ** (-torch.arange(0, d, 2) / d)
    u, v = x[..., ::2], x[..., 1::2]
    c, s = angle.cos(), angle.sin()
    return torch.stack([u * c - v * s, v * c + u * s], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        assert d % (2 * heads) == 0 and heads % 2 == 0
        self.h = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.qn = nn.LayerNorm(d)
        self.kn = nn.LayerNorm(d)

    def forward(self, x, mem, query, key, price=True):
        qt, qp, valid = query
        kt, kp, occupied = key

        def heads(a):
            return a.unflatten(-1, (self.h, -1)).transpose(1, 2)

        q = heads(self.q(self.qn(x)))
        k, v = self.kv(self.kn(mem)).chunk(2, -1)
        score = (
            rotate(q, qt) @ rotate(heads(k), kt).transpose(-1, -2) / q.size(-1) ** 0.5
        )
        if price:
            # In artificial units, only when both coordinates are visible.
            bias = -0.5 * ((qp[:, :, None] - kp[:, None, :]) / 0.45) ** 2
            bias = bias.masked_fill(~(valid[:, :, None] & occupied[:, None, :]), 0.0)
            score = (
                score
                + bias[:, None]
                * (torch.arange(self.h) < self.h // 2)[None, :, None, None]
            )
        score = score.masked_fill(~occupied[:, None, None, :], -torch.inf)
        return self.out((score.softmax(-1) @ heads(v)).transpose(1, 2).flatten(-2))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.att = Attention(d, heads)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x, pos):
        # A window query is never assigned a fictitious price.
        x = x + self.att(x, x, pos, pos, price=False)
        return x + self.ff(x)


class Model(nn.Module):
    def __init__(self, d=48, heads=4):
        super().__init__()
        self.bar = nn.Linear(5, d)
        self.conv = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2, groups=d), nn.GELU(), nn.Conv1d(d, d, 1)
        )
        self.patch = nn.Linear(40, d)
        self.root = nn.Parameter(torch.randn(1, 1, d) * 0.05)
        self.layers = nn.ModuleList([Block(d, heads) for _ in range(2)])
        self.back = Attention(d, heads)
        self.price = nn.Linear(d, 4)
        self.delta = nn.Linear(d, 4, bias=False)
        self.path = nn.Linear(d, 16)
        self.read = nn.Linear(d, 2)
        self.ask = nn.Linear(d, 2)

    def forward(self, x, mask, phase, price=True):
        b, n, _ = x.shape
        clean = x.masked_fill(mask[..., None], 0)
        local = self.bar(torch.cat([clean, (~mask)[..., None]], -1))
        local = local + self.conv(local.transpose(1, 2)).transpose(1, 2)
        p, t, level, valid = pack(clean, mask, phase)
        seq = torch.cat([self.patch(p), self.root.expand(b, -1, -1)], 1)
        pos = (
            torch.cat([t, t.new_full((b, 1), n)], 1),
            None,
            torch.cat([valid, valid.new_ones(b, 1)], 1),
        )
        for layer in self.layers:
            seq = layer(seq, pos)
        qpos = (torch.arange(n).expand(b, -1), clean[:, :, 3], ~mask)
        h = local + self.back(local, seq[:, :-1], qpos, (t, level, valid), price=price)
        return h, seq[:, -1], local
