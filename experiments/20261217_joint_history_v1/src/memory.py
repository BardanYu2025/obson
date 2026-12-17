"""A per-endpoint dyadic encoder, either all sliding outputs or one exact tree per endpoint."""

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("closed", "bar", "active")


def rotation(phase, width):
    a = phase[..., None] * (
        10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
    )
    return torch.stack([a.cos(), a.sin()], -1)


def rotate(x, trig):
    c, s = trig.unbind(-1)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class Merge(nn.Module):
    def __init__(self, d, nhead, span):
        super().__init__()
        self.width = d // nhead
        self.heads = nhead
        self.pair = nn.Linear(2 * d, d, bias=False)
        with torch.no_grad():
            for m in self.pair.weight.chunk(2, dim=1):
                nn.init.orthogonal_(m)
            self.pair.weight.mul_(0.5**0.5)
        self.join = nn.Parameter(torch.randn(d) / (2 * span) ** 0.5)
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d)
        )
        self.register_buffer("trig", rotation(torch.tensor(-span), self.width).float())

    def forward(self, old, recent, gap):
        u = self.pair(torch.cat((old, recent), -1)) + gap * self.join
        a, b = self.norm(old), self.norm(recent)
        k1, v1 = self.kv(a).chunk(2, -1)
        k2, v2 = self.kv(b).chunk(2, -1)

        def heads(x):
            return x.unflatten(-1, (self.heads, self.width))

        value = (heads(self.q(b)) * (rotate(heads(k1), self.trig) - heads(k2))).sum(
            -1, keepdim=True
        ) / self.width**0.5
        gate = value.sigmoid()
        mixing = (gate * heads(v1) + (1 - gate) * heads(v2)).flatten(-2)
        y = u + 0.2 * self.out(mixing)
        return y + 0.2 * self.ff(y)


class Read(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.width = d // heads
        self.heads = heads
        self.pre = nn.LayerNorm(d, elementwise_affine=False)
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        self.register_buffer(
            "trig", rotation(torch.arange(-511, 1), self.width).float()
        )

    def forward(self, h, tokens, mode, override=None):
        if mode == "closed":
            u = self.pre(h)
            # A width-2d MLP with the same four parameter matrices, no token access.
            return h + 0.5 * (self.v(F.gelu(self.q(u))) + self.o(F.gelu(self.k(u))))
        if mode not in ("active", "bar"):
            raise ValueError(mode)
        t = tokens.shape[1]
        source = h if mode == "active" else tokens[:, -1]
        if override is not None:
            source = override
        q = self.q(self.pre(source)).reshape(len(h), self.heads, 1, self.width)
        x = self.pre(tokens)

        def proj(a):
            return a.view(len(h), t, self.heads, self.width).transpose(1, 2)

        k = rotate(proj(self.k(x)), self.trig[-t:])
        y = F.scaled_dot_product_attention(q, k, proj(self.v(x)))
        return h + 0.5 * self.o(y.flatten(1))


class Encoder(nn.Module):
    def __init__(self, d=48, heads=3):
        super().__init__()
        if d % heads or (d // heads) % 2:
            raise ValueError()
        self.d = d
        self.stem = nn.Linear(4, d)
        self.sensor = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([Merge(d, heads, 2**k) for k in range(9)])
        self.read = Read(d, heads)

    def prepare(self, x, shown):
        if x.ndim != 3 or x.shape[-1] != 4:
            raise ValueError("fields")
        if shown is None:
            shown = torch.ones_like(x[..., 0], dtype=torch.bool)
        vis = shown[..., None]
        val = torch.cat((x[..., 1:] * vis, vis.to(x)), -1)
        e = self.stem(val) + 0.2 * self.sensor(val)
        both = shown[:, 1:] & shown[:, :-1]
        g = torch.cat(
            (torch.zeros_like(x[:, :1, :1]), x[:, 1:, :1] * both[..., None]), 1
        )
        return e, g

    def tree(self, e, g):
        # Exactly 512 real leaves. Each interior join is introduced once.
        if e.shape[1] != 512:
            raise ValueError("full window")
        h = e
        for k, block in enumerate(self.layers):
            s = 2**k
            h = block(h[:, ::2], h[:, 1::2], g[:, s :: 2 * s])
        return h[:, 0]

    def raw(self, e, g):
        # A gap belongs to an edge. The first token of each read cannot use the preceding bar.
        return torch.cat((e[:, :1], e[:, 1:] + g[:, 1:] * self.layers[0].join), 1)

    def forward(self, x, mode, shown=None, diagnose=False):
        e, g = self.prepare(x, shown)
        root = self.tree(e, g)
        tokens = self.raw(e, g) if mode != "closed" else None
        out = self.read(root, tokens, mode)
        if not diagnose:
            return out
        if mode != "active":
            raise ValueError()
        return (
            out,
            root,
            self.read(root, tokens, mode, root.roll(1, 0)),
            self.read(root, tokens.roll(1, 0), mode),
        )

    def stream(self, x, mode, shown=None):
        # Dense reference: compute every prefix, with truncated context during warm-up.
        e, g = self.prepare(x, shown)
        h = e
        for k, block in enumerate(self.layers):
            s = 2**k
            if h.shape[1] <= s:
                break
            # For endpoints 0..s-1 only the lower-order prefix is available.
            edge = torch.arange(s, h.shape[1]) - s + 1
            h = torch.cat([h[:, :s], block(h[:, :-s], h[:, s:], g[:, edge])], dim=1)
        if mode == "closed":
            return self.read(h, None, mode)
        return torch.stack(
            [
                self.read(
                    h[:, i],
                    self.raw(
                        e[:, max(0, i - 511) : i + 1], g[:, max(0, i - 511) : i + 1]
                    ),
                    mode,
                )
                for i in range(h.shape[1])
            ],
            1,
        )
