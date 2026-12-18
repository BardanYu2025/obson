"""A single real-valued record per window. No price bypass in any reader."""

import torch
from torch import nn
import torch.nn.functional as F

N = 512
P = 8
D = 1536


class Metric(nn.Module):
    def __init__(self, d=D, rank=24, cap=8.0):
        super().__init__()
        self.u = nn.Parameter(torch.randn(d, rank) * (0.4 / d**0.5))
        self.cap = cap
        self.bend = False
        self.rotation = nn.Parameter(torch.zeros(24, 24))
        self.gain = nn.Parameter(torch.zeros(24))

    def warp(self, x, back=False):
        # Q = Cayley(antisymmetric), strictly positive slopes in both arms.
        s = self.rotation - self.rotation.T
        eye = torch.eye(24, device=x.device, dtype=x.dtype)
        q = torch.linalg.solve(eye + s, eye - s)
        a = x.reshape(-1, 24) @ q
        gain = 0.8 * self.gain.tanh()
        sign = a.sign() if self.bend else torch.ones_like(a)
        factor = 1 + gain * sign
        out = a / factor if back else a * factor
        return (out @ q.T).reshape_as(x)

    def encode(self, x):
        return self.mult(self.warp(x))

    def restore(self, z):
        return self.warp(self.mult(z, True), True)

    def mult(self, x, back=False):
        # I + (cap-1) U (I+U'U)^-1 U'. Never build a D x D map.
        u = self.u
        gram = u.T @ u
        eye = torch.eye(gram.shape[0], device=x.device, dtype=x.dtype)
        a = eye + (self.cap if back else 1.0) * gram
        low = torch.linalg.solve(a, (x @ u).T).T
        return x + ((1 - self.cap) if back else (self.cap - 1)) * (low @ u.T)


def rotate(x, trig):
    c, s = trig
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * c - b * s, b * c + a * s], -1).flatten(-2)


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.att = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 96))
        self.out = nn.Linear(32, 32)
        self.ff = nn.Sequential(
            nn.LayerNorm(32), nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)
        )
        pos = (P * torch.arange(N // P)[:, None] + 3.5) * 10000.0 ** (
            -torch.arange(4) / 4
        )
        self.register_buffer("trig", torch.stack([pos.cos(), pos.sin()]))

    def forward(self, p):
        q, k, v = [
            x.unflatten(-1, (4, 8)).transpose(1, 2) for x in self.att(p).chunk(3, -1)
        ]
        scores = F.scaled_dot_product_attention(
            rotate(q, self.trig), rotate(k, self.trig), v
        )
        p = p + self.out(scores.transpose(1, 2).flatten(-2))
        return p + self.ff(p)


def view(x, m):
    # x = log-return, open minus close, upper wick, lower wick.
    # At each visible run start subtract its own open. A hidden close cannot leak.
    start = m & ~F.pad(m[:, :-1], (1, 0), value=False)
    f = x.masked_fill(~m[..., None], 0)
    return torch.cat(
        [
            torch.where(start, -f[:, :, 1], f[:, :, 0])[..., None],
            f[:, :, 1:],
            m[..., None],
        ],
        -1,
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(5, 24), nn.GELU(), nn.Linear(24, 24))
        self.chunk = nn.Linear(40, 32)
        self.global_net = nn.Sequential(Context(), Context())
        self.kv = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 48))
        self.query = nn.Linear(24, 24)
        self.mix = nn.Linear(24, 24)
        self.write = nn.Linear(P * 24 + 32, 24)
        self.metric = Metric()
        self.reader = nn.Linear(24, 32)
        self.edge = nn.Linear(D, 8)
        self.unseen = nn.Linear(D, 16)

    def form(self, x, m, guard):
        h = view(x, m)
        local = self.local(h)
        chunks = self.global_net(self.chunk(h.flatten(1).unflatten(1, (64, 40))))
        # Linear attention to the contextualized chunks. All 512 positions read.
        k, v = self.kv(chunks).chunk(2, dim=-1)
        k = F.elu(k) + 1
        q = F.elu(self.query(local)) + 1
        weights = q @ (k.transpose(1, 2) @ v)
        denom = q @ k.sum(1).unsqueeze(-1)
        enriched = local + self.mix(weights / denom.clamp_min(1e-6))
        writes = self.write(torch.cat([enriched.reshape(len(x), 64, 192), chunks], -1))
        h = writes.flatten(1)
        # Both branches give the identical forward value. Only route the contrastive
        # derivative differently. The deployment interface returns exactly one z.
        z = self.metric.encode(h)
        return z, self.metric.encode(h.detach() if guard else h)

    def forward(self, x, m):
        return self.form(x, m, False)[0]

    def invert(self, z):
        return self.metric.restore(z)

    def read(self, z):
        return self.reader(self.invert(z).reshape(-1, 64, 24)).reshape(-1, N, 4)
