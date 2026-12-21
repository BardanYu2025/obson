"""One integer vector. Only earlier opening gaps are changed by the learned writer."""

import torch
from torch import nn
from torch.nn import functional as F

N = 512
K = 32


def rounded(x):
    return x + (torch.round(x) - x).detach()


def bounded(x, cap=3.0, unit=128):
    return rounded(x.clamp(-cap, cap) * unit) / unit


def smooth(x, s):
    # No gradients needed on raw input. Keep all distinctions at the price layer.
    y = x.double()
    return (torch.round(1024 * y / (s + y.abs())) / 1024).float()


def basis():
    mat = torch.ones((1, 1))
    for _ in range(9):
        mat = torch.cat((torch.cat((mat, mat), 1), torch.cat((mat, -mat), 1)), 0)
    # Nonconstant columns, exclude one row. No learned readout parameters here.
    return mat[1:, 1 : K + 1]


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
    # A and B must not depend on the carrier fields (past gaps).
    p = timeline(q)
    geo = p[:, :-1, 1:] - p[:, -1:, 3:]
    a = q[:, :-1, [0, 2, 3]]
    # endpoints are O,H,L,C, all measured from the same previous close.
    last = p[:, -1]
    return a, geo, last


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("P", basis())
        t = torch.arange(511, 0, -1)[:, None]
        self.register_buffer("age", smooth(t, torch.tensor([[4, 16, 64, 256]])))
        self.key = Layer(10, 24)
        self.logits = Layer(24, 8)
        self.query = Layer(8, 8)
        self.value = Layer(16, 12)
        self.project = Layer(8 * 12 + 8, 48)
        self.write = Layer(48, K)
        self.path = nn.Linear(K, 16 * 4)
        self.delta = nn.Linear(K, 4)
        self.blank = nn.Linear(K, 4)
        self.relate = nn.Linear(K, 16 * 4)
        self.pair = nn.Linear(K, 1, bias=False)

    def parts(self):
        aux = [
            list(m.parameters())
            for m in (self.path, self.delta, self.blank, self.relate, self.pair)
        ]
        rest = {id(v) for group in aux for v in group}
        return [[p for p in self.parameters() if id(p) not in rest], *aux]

    def features(self, q, spatial):
        a, geo, last = coordinates(q)
        time = self.age.expand(len(q), -1, -1)
        local = smooth(a, 100)
        dist = smooth(geo, 400)
        key = torch.cat([time, local, dist if spatial else smooth(a, 400)], -1)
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
        x = torch.cat((rep.flatten(1), bounded(ask)), 1)
        hidden = bounded(F.relu(self.project(x)))
        f = bounded(self.write(hidden), 2)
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
                hidden=hidden,
                features=f,
            )
        return f, weights

    def offset(self, q, spatial, valid=None):
        x, _ = self.context(q, spatial, valid)
        return rounded((x @ self.P.T * 12).clamp(-256, 256))

    def forward(self, q, spatial, valid=None):
        z = q.clone()
        z[:, :-1, 1] = q[:, :-1, 1] + self.offset(q, spatial, valid)
        return z

    def recover(self, z, spatial):
        q = z.clone()
        q[:, :-1, 1] = z[:, :-1, 1] - self.offset(z, spatial)
        return q

    def read(self, z):
        # Always a single fixed linear projection of the persisted state.
        return (z[:, :-1, 1].double() @ self.P.double() / (511 * 12)).float()
