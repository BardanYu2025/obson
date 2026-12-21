"""One integer vector. Reversible bit interleaving. History sees all opening gaps."""

import torch
from torch import nn
from torch.nn import functional as F

N = 512
K = 32
LEARNED = 30
BITS = 10
SLOTS = LEARNED * BITS


def rounded(x):
    return x + (torch.round(x) - x).detach()


def bounded(x, cap=3.0, unit=128):
    return rounded(x.clamp(-cap, cap) * unit) / unit


def smooth(x, s):
    # No gradients needed on raw input. Keep all distinctions at the price layer.
    y = x.double()
    return (torch.round(1024 * y / (s + y.abs())) / 1024).float()


def gap_moments(g):
    # A displacement has an address at every lag. No repeated clock rows.
    b = g.double() / (100 + g.double().abs())
    time = (torch.arange(511, device=g.device, dtype=torch.float64) - 255) / 256
    return (torch.stack((b.sum(1), (b * time).sum(1)), 1) / 32).float()


class Layer(nn.Linear):
    def forward(self, x):
        return F.linear(x, bounded(self.weight, 1.5), bounded(self.bias, 2))


def timeline(q):
    # Integer r, gap, H-C, C-L. Relative to the previous close at the endpoint.
    r, g, u, d = q.long().unbind(-1)
    c = r.cumsum(1)
    c = c - c[:, -2:-1]
    return torch.stack((c - r + g, c + u, c - d, c), -1)


def coordinates(q):
    # The bit plane is separate from the quote, so historical opening gaps can enter both paths.
    p = timeline(q)
    geo = p[:, :-1, 1:] - p[:, -1:, 3:]
    a = q[:, :-1]
    # endpoints are O,H,L,C, all measured from the same previous close.
    last = p[:, -1]
    return a, geo, last


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("powers", (2 ** torch.arange(BITS)).float())
        t = torch.arange(511, 0, -1)[:, None]
        self.register_buffer("age", smooth(t, torch.tensor([[4, 16, 64, 256]])))
        self.key = Layer(11, 24)
        self.logits = Layer(24, 8)
        self.query = Layer(8, 8)
        self.value = Layer(17, 12)
        self.project = Layer(8 * 12, 48)
        self.write = Layer(48, LEARNED)
        self.path = nn.Linear(K, 16 * 4)
        self.delta = nn.Linear(K, 4)
        self.change = nn.Linear(K, 5, bias=False)
        self.blank = nn.Linear(K, 4)
        self.relate = nn.Linear(K, 16 * 4)
        self.pair = nn.Linear(K, 1, bias=False)

    def parts(self):
        aux = [
            list(m.parameters())
            for m in (self.path, self.delta, self.blank, self.relate, self.pair)
        ]
        aux[1] += list(self.change.parameters())
        rest = {id(v) for group in aux for v in group}
        return [[p for p in self.parameters() if id(p) not in rest], *aux]

    def features(self, q, spatial):
        assert spatial is True
        a, geo, last = coordinates(q)
        time = self.age.expand(len(q), -1, -1)
        local = smooth(a, 100)
        dist = smooth(geo, 400)
        key = torch.cat([time, local, dist], -1)
        # All four arms use the same spatial keys and the same value inputs.
        val = torch.cat([time, local, dist, smooth(geo, 80), smooth(geo, 1600)], -1)
        ask = torch.cat([smooth(last, 100), smooth(last, 800)], -1)
        return key, val, ask

    def context(self, q, spatial, valid=None, inspect=None):
        key, val, ask = self.features(q, spatial)
        k = bounded(self.logits(bounded(F.relu(self.key(key)))))
        bias = bounded(self.query(ask))
        # Bounded positive kernel. Fixed-point sum, normalize after summation.
        weights = rounded(16 * (k + bias[:, None] + 1.5).clamp(0, 3.875).square()) + 1
        if valid is not None:
            weights = weights * valid[:, :-1, None]
        values = rounded(64 * self.value(val).clamp(-1.99, 1.99))
        total = weights.transpose(1, 2) @ values
        norm = weights.sum(1)[:, :, None].clamp_min(1)
        rep = rounded(2 * total.double() / norm.double()).float() / 128
        # Terminal information can only modulate history. No standalone terminal features.
        conditioned = bounded(rep * (1 + 0.5 * bias[:, :, None]))
        x = conditioned.flatten(1)
        hidden = bounded(F.relu(self.project(x)))
        raw = self.write(hidden)
        f = bounded(raw, 2)
        if inspect is not None:
            inspect.update(
                key=key,
                value_input=val,
                keys=k,
                weights=weights,
                values=values,
                totals=total,
                norm=norm,
                pooled=total.double() / norm.double() / 64,
                rounded_pool=rep,
                conditioned=conditioned,
                hidden=hidden,
                raw=raw,
                features=f,
            )
        return f, weights

    def forward(self, q, spatial, valid=None):
        f, _ = self.context(q, spatial, valid)
        code = 128 * f + 256
        # One indivisible [512,4] integer record. First 300 gaps carry one low bit each.
        bits = ((code.detach().long()[:, :, None] & self.powers.long()) != 0).float()
        # Quantization uses a straight-through derivative. The decoded integer code
        # has unit derivative via the low bit; this expression is exactly zero in forward.
        bits[:, :, 0] += code - code.detach()
        z = q.clone()
        z[:, :SLOTS, 1] = 2 * q[:, :SLOTS, 1] + bits.flatten(1)
        return z

    def recover(self, z, spatial):
        assert spatial is True
        q = z.clone()
        q[:, :SLOTS, 1] = torch.floor(z[:, :SLOTS, 1] / 2)
        return q

    def read(self, z):
        word = z[:, :SLOTS, 1]
        digits = word.remainder(2).reshape(-1, LEARNED, BITS)
        learned = ((digits * self.powers).sum(2) - 256) / 128
        g = torch.cat([torch.floor(word / 2), z[:, SLOTS:-1, 1]], 1)
        return torch.cat((learned, gap_moments(g)), 1)

    def aligned_difference(self, z, neutral):
        # Same historical quotes only. Low-bit differences can be negative.
        assert torch.equal(
            self.recover(z, True)[:, :-1], self.recover(neutral, True)[:, :-1]
        )
        delta = (z - neutral)[:, :SLOTS, 1].reshape(-1, LEARNED, BITS)
        learned = (delta * self.powers).sum(2) / 128
        return torch.cat((learned, learned.new_zeros(len(delta), 2)), 1)
