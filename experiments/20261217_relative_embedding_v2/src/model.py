"""Synthetic checks for the single-vector interface. No training runner."""

import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 256
MAX_BARS = 512
HEADS = 4
HEAD_DIM = WIDTH // HEADS


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 2 * WIDTH),
            nn.GELU(),
            nn.Linear(2 * WIDTH, WIDTH),
        )
        freq = 10000.0 ** (-torch.arange(0, HEAD_DIM, 2) / HEAD_DIM)
        angle = torch.arange(MAX_BARS + 1)[:, None] * freq
        self.register_buffer("cs", angle.cos())
        self.register_buffer("sn", angle.sin())

    def rotate(self, x):
        n = x.size(2)
        a, b = x[..., ::2], x[..., 1::2]
        cs, sn = self.cs[:n], self.sn[:n]
        return torch.stack((a * cs - b * sn, a * sn + b * cs), -1).flatten(-2)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(b, n, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        )
        # Only already-closed candles. One endpoint per independently encoded window.
        u = F.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v)
        x = x + self.out(u.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class Encoder(nn.Module):
    """Both public retrieval and diagnostic tasks receive only the returned z."""

    def __init__(self):
        super().__init__()
        self.token = nn.Linear(4, WIDTH, dtype=torch.float64)
        self.summary = nn.Parameter(torch.randn(1, 1, WIDTH) * 0.02)
        self.missing = nn.Parameter(torch.randn(1, 1, WIDTH) * 0.02)
        self.layers = nn.Sequential(Block(), Block())
        self.project = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH, bias=False)
        )

    def forward(self, fields, hole=None):
        if (
            fields.ndim != 3
            or fields.size(-1) != 4
            or not 1 <= fields.size(1) <= MAX_BARS
        ):
            raise ValueError("fields")
        if (
            not torch.isfinite(fields).all()
            or fields[:, 0, 0].any()
            or (fields[..., 2:] < 0).any()
        ):
            raise ValueError("invalid relative prices")
        if fields.dtype != torch.float64 or self.token.weight.dtype != torch.float64:
            raise TypeError("preserve double precision through price projection")
        x = fields
        if hole is not None:
            i, j = hole
            if not 0 < i < j < x.size(1):
                raise ValueError("interior hole [i,j)")
            x = fields.clone()
            x[:, i:j] = 0
            # The first gap following a hole uses a hidden close.
            x[:, j, 0] = 0
        tokens = self.token(torch.asinh(x)).to(self.summary.dtype)
        if hole is not None:
            tokens = torch.cat(
                (tokens[:, :i], self.missing.expand(len(x), j - i, -1), tokens[:, j:]),
                1,
            )
        h = self.layers(torch.cat((tokens, self.summary.expand(len(x), -1, -1)), 1))
        return F.normalize(self.project(h[:, -1]), dim=-1)


def log_quotes(fields):
    """Differentiable relative OHLC in log bp with first open as zero."""
    gap, body, u, d = fields.unbind(-1)
    c = torch.cumsum(gap + body, 1)
    o = c - body
    return torch.stack((o, torch.maximum(o, c) + u, torch.minimum(o, c) - d, c), -1)


class PriceProbe(nn.Module):
    """A single affine readout for all positions, no access to encoder internals."""

    def __init__(self):
        super().__init__()
        self.rows = nn.Linear(WIDTH, MAX_BARS * 4)

    def forward(self, z):
        if z.ndim != 2 or z.size(1) != WIDTH:
            raise ValueError("one stored vector per 512-bar window")
        out = self.rows(z * math.sqrt(WIDTH)).view(-1, MAX_BARS, 4)
        gap, body, u, d = out.unbind(-1)
        gap = torch.cat((torch.zeros_like(gap[:, :1]), gap[:, 1:]), 1)
        return torch.stack((gap, body, u.abs(), d.abs()), -1)

    def query(self, z, start, stop):
        if not 0 <= start < stop <= MAX_BARS:
            raise ValueError("address [start,stop)")
        return log_quotes(self(z))[:, start:stop]
