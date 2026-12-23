"""One prefix state. Only artificial data in this study."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rot(x, a):
    u, v = x.chunk(2, -1)
    s, c = a.sin().to(x.dtype), a.cos().to(x.dtype)
    return torch.cat((u * c - v * s, u * s + v * c), -1)


def ff(d):
    return nn.Sequential(
        nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
    )


def masked(x, mask):
    return F.softmax(x.masked_fill(~mask, -1e30), -1) * mask


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.value = nn.Linear(d, d)
        self.pos = nn.Parameter(torch.rand(d // 2) * math.pi)
        self.price = nn.Parameter(torch.randn(d // 2) * 0.25)
        self.out = nn.Linear(d, d)
        self.ff = ff(d)

    def sv(self, x, c):
        i = torch.arange(x.shape[1], device=x.device)
        theta = (
            i[:, None] * self.pos.double() + c[..., None].double() * self.price.double()
        )
        q, k = self.qk(x).chunk(2, -1)
        return (rot(q, theta) @ rot(k, theta).transpose(-1, -2)) / math.sqrt(
            q.shape[-1]
        ), self.value(x)

    def forward(self, x, c, keep):
        if getattr(self, "point", False):
            return x + self.ff(x)
        s, v = self.sv(x, c)
        h = x + self.out(masked(s, keep) @ v)
        return h + self.ff(h)


class Encoder(nn.Module):
    def __init__(self, n, d, D):
        super().__init__()
        self.up = nn.Linear(4, d)
        self.f = ff(d)
        self.attn = Attention(d)
        self.path = Attention(d)
        self.write = nn.Linear(d, D)
        self.freq = nn.Parameter(torch.rand(D // 2) * (2 * math.pi))
        self.register_buffer("i", torch.arange(n))

    def history(self, x, start):
        # For training the slice ends at x.size(1). Evaluation can request only its last row.
        m = x.size(1)
        if not 0 <= start < m <= len(self.i):
            raise ValueError("Invalid prefix range")
        i = self.i[:m]
        lag = i[:, None] - i
        b = self.up(x)
        h = self.attn(b + self.f(b), x[..., 1], lag >= 0)
        if getattr(self.path, "point", False):
            return (h + self.path.ff(h))[:, None].expand(-1, m - start, -1, -1), lag[
                start:
            ]
        s, v = self.path.sv(h, x[..., 1])
        end = s[:, start:]
        # [parent, endpoint, remembered bar, intermediate bar]
        logits = (
            end[:, :, None, :]
            - end[:, :, :, None]
            - s.diagonal(dim1=-2, dim2=-1)[:, None, None, :]
            + s.transpose(1, 2)[:, None]
        )
        inside = (lag[start:, None, :] > 0) & (lag[None, :, :] < 0)
        a = masked(logits, inside)
        y = h[:, None] + self.path.out(a @ v[:, None])
        y = y + self.path.ff(y)
        return y, lag[start:]

    def forward(self, x, anchor, start=0):
        y, age = self.history(x, start)
        r = rot(self.write(y), age[..., None] * self.freq)
        return (
            F.normalize((r * (age >= 0)[..., None]).sum(2), dim=-1)
            * anchor.to(r.dtype)[:, None, None]
        )


class Decoder(nn.Module):
    def __init__(self, n, d, D):
        super().__init__()
        self.n = n
        self.freq = nn.Parameter(torch.rand(D // 2) * (2 * math.pi))
        self.project = nn.Linear(D, d, bias=False)
        self.summary = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 2))
        self.attn = Attention(d)
        self.level = nn.Linear(d, 1)
        self.out = nn.Linear(d, 4)
        self.register_buffer("age", torch.arange(n))

    def forward(self, z, backup=False):
        # No true length, price level, other rows or external query features.
        v = F.normalize(z, dim=-1)
        r = self.project(rot(v[:, None, :], self.age[:, None] * self.freq)) * math.sqrt(
            v.shape[1]
        )
        j = self.age[None, :, None].expand(len(z), -1, -1) / self.n
        score, scale = self.summary(torch.cat((r, j), -1)).unbind(-1)
        last = score.argmax(1)
        g = F.softplus(scale.gather(1, last[:, None])) + 0.01
        ok = self.age <= last[:, None]
        x = (r / g[..., None]).flip(1)
        keep = ok.flip(1)
        if backup:
            x = torch.cat((x, x))
            keep = torch.cat((keep, torch.ones_like(keep)))
        out = self.attn(x, self.level(x).squeeze(-1), keep[:, None, :])
        o, c, u, lower_raw = self.out(out.flip(1)).unbind(-1)
        quote = torch.stack(
            (
                o,
                torch.maximum(o, c) + F.softplus(u),
                torch.minimum(o, c) - F.softplus(lower_raw),
                c,
            ),
            -1,
        )
        return score, ok, quote[: len(z)], quote[len(z) :]


class Model(nn.Module):
    def __init__(self, n=512, width=128, dimension=4096):
        super().__init__()
        self.n = n
        self.encoder = Encoder(n, width, dimension)
        self.decoder = Decoder(n, width, dimension)


def factors(ohlc, unit):
    # Price conversion in double precision before the first network projection.
    p = ohlc.double()
    anchor = p[:, 0, 0]
    q = (torch.log(p) - torch.log(anchor)[:, None, None]) * (10000 / unit)
    o, h, low, c = q.unbind(-1)
    return (
        torch.stack(
            (o, c, h - torch.maximum(o, c), torch.minimum(o, c) - low), -1
        ).float(),
        q.float(),
        anchor,
    )


def mass(n):
    i = torch.arange(n)
    row = i[:, None]
    age = row - i
    common = 1 / (row + 1) + 1 / (n - i)
    return (age >= 0) * (common + 1 / (n - age)) / (3 * n)


def cost(e, radius):
    x = e.abs()
    local = x / (1 + x)
    if radius is None or radius == 1:
        return local
    middle = 0.5 + (x - 1) * 0.25
    # Tail is C1 at radius and its supremum is (1+radius)/2.
    tail = 0.25 * (1 + radius) + 0.25 * (1 + radius) * ((x - radius) / (1 + x))
    return torch.where(x <= 1, local, torch.where(x <= radius, middle, tail))


def ceiling(radius):
    return 1.0 if radius is None else 0.5 * (1 + radius)


def candle(e, radius):
    mean = e.mean(-1)
    shape = torch.linalg.vector_norm(e - mean[..., None], dim=-1) * 0.5
    return cost(mean, radius) + cost(shape, None)


def components(out, z, q, anchor, start, n, unit, weight, radius):
    # Unreduced across prefix chunks: sum slices, never average slice means.
    score, ok, hard, backup = out
    b, t = z.shape[:2]
    i = torch.arange(n, device=z.device)
    row = i[start : start + t]
    age = row[:, None] - i
    ix = age.clamp_min(0)

    def align(y):
        return y.reshape(b, t, n, -1)[:, i[:t, None], ix]

    # In exact arithmetic ||z|| is the first open, so its derivative w.r.t. weights is zero.
    # Keep the actual serialized norm error in the cost. Do not backpropagate roundoff.
    offset = (
        torch.log(z.detach().norm(dim=2).double() / anchor[:, None]) * (10000 / unit)
    ).to(q.dtype)

    def error(y):
        return align(y) + offset[..., None, None] - q[:, None]

    m = align(ok[..., None])[..., 0]
    eh, eb = error(hard), error(backup)

    def term(a, b, seen):
        return torch.where(seen, cost(a, None), 1.0 + cost(b, None))

    if radius is None:
        total = term(eh, eb, m[..., None]).sum(-1)
    else:
        total = 4 * torch.where(
            m, candle(eh, radius), (1 + ceiling(radius)) + candle(eb, radius)
        )
    delta = term(
        eh[..., 3].diff(dim=2), eb[..., 3].diff(dim=2), m[..., 1:] & m[..., :-1]
    )
    w = weight[start : start + t]
    fields = (total + torch.cat((torch.zeros_like(total[:, :, :1]), delta), 2)) / (
        4 + (i > 0).float()
    )
    price = (fields * w).sum() / b
    length = F.cross_entropy(score, row.repeat(b), reduction="sum") / (b * n)
    return price, length
