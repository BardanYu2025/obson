"""Scaled ordinary-query witness of KLINE_RETURN_QUERY; input and output in log bp."""

import math
import torch
from torch import nn
import torch.nn.functional as F
from .tape import N, TRAIN

D, HEADS, DEPTH = 32, 2, 6
FREQ = D // HEADS // 2
WIDTH = 8 * N
CONTENT = WIDTH - 3


def ortho(x):
    # Sign chosen so a matrix already on the Stiefel manifold is unchanged.
    q, r = torch.linalg.qr(x)
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


def matrix(m, n):
    return nn.Parameter(nn.init.orthogonal_(torch.empty(m, n)))


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = matrix(N, N)
        self.fold = nn.ParameterList([matrix(2 * D, D) for _ in range(2)])
        self.end = nn.Parameter(torch.randn(3, WIDTH) / math.sqrt(WIDTH))

    def matrices(self):
        return ortho(self.time), [ortho(a) for a in self.fold], F.normalize(self.end, dim=1).unbind()

    @staticmethod
    def pack(h, matrices):
        q, folds, vectors = matrices
        h = q @ h
        for b in folds:
            h = h.reshape(len(h), -1, 2 * D) @ b
        v = h.flatten(1)
        for w in vectors:
            v = v - 2 * (v @ w)[:, None] * w
        return v[:, :CONTENT].contiguous()

    @staticmethod
    def unpack(c, matrices):
        q, folds, vectors = matrices
        v = F.pad(c, (0, 3))
        for w in reversed(vectors):
            v = v - 2 * (v @ w)[:, None] * w
        h = v.reshape(len(v), -1, D)
        for b in reversed(folds):
            h = (h @ b.T).reshape(len(v), -1, D)
        return q.T @ h


def path(scores, inside):
    # [batch,head,query,key,interior]. No empty-row softmax over -inf.
    jk = scores.unsqueeze(-2)
    diag = scores.diagonal(dim1=-2, dim2=-1)[..., None, None, :]
    d = jk - scores.unsqueeze(-1) - diag + scores.transpose(-1, -2).unsqueeze(-3)
    weight = torch.softmax(jk.masked_fill(~inside, -1e20), -1) * inside
    return (weight * d).sum(-1)


class FF(nn.Module):
    def __init__(self):
        super().__init__()
        self.fn = nn.Sequential(
            nn.RMSNorm(D, eps=1e-6), nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)
        )
        self.fn[-1].weight.data.mul_((2 * DEPTH) ** -0.5)
        nn.init.zeros_(self.fn[-1].bias)

    def forward(self, h):
        return h + self.fn(h)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(D, eps=1e-6)
        self.qkv = nn.Linear(D, 3 * D)
        self.merge = nn.Linear(D, D)
        self.merge.weight.data.mul_((2 * DEPTH) ** -0.5)
        nn.init.zeros_(self.merge.bias)
        self.ff = FF()
        self.freq = nn.Parameter(torch.randn(2, HEADS, FREQ) * 0.45)
        self.gamma = nn.Parameter(torch.zeros(HEADS, 1, 1))
        self.neighbor = nn.Parameter(torch.zeros(2, HEADS, 1, 2 * FREQ))

    def forward(self, h, price, index, inside):
        q, k, v = self.qkv(self.norm(h)).view(len(h), N, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
        angle = (
            index[None, :, None] * self.freq[0, :, None, :]
            + price[:, None, :, None] * self.freq[1, :, None, :]
        )
        co, si = angle.cos(), angle.sin()

        def rotate(x):
            a, b = x.chunk(2, -1)
            return torch.cat((co * a - si * b, si * a + co * b), -1)

        scores = (rotate(q) @ rotate(k).transpose(-1, -2)) / math.sqrt(2 * FREQ)
        weights = torch.softmax(scores + self.gamma * path(scores, inside), -1)
        u = v + self.neighbor[0] * F.pad(v[..., :-1, :], (0, 0, 1, 0))
        u = u + self.neighbor[1] * F.pad(v[..., 1:, :], (0, 0, 0, 1))
        return self.ff(h + self.merge((weights @ u).transpose(1, 2).reshape_as(h)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        i = torch.arange(N)
        self.register_buffer("time", (i - (N - 1)).float())
        self.register_buffer("last", (i == N - 1).float()[None, :, None])
        left, r, k = i[:, None, None], i[None, :, None], i[None, None, :]
        self.register_buffer("inside", (torch.minimum(left, r) < k) & (k < torch.maximum(left, r)))
        self.start = nn.Sequential(nn.Linear(4, D), FF())
        self.end = nn.Parameter(torch.zeros(D))
        self.encoder = nn.ModuleList(Block() for _ in range(DEPTH))
        self.joint = Joint()
        self.reader = nn.ModuleList(Block() for _ in range(DEPTH))
        self.offset = nn.Parameter(torch.zeros(2, D))
        self.price = nn.Linear(D, 4)
        self.aux = nn.Linear(CONTENT, len(TRAIN) * 4)
        self.register_buffer("after_first", (i != 0).float()[None, :, None])

    def groups(self):
        enc = [
            self.end,
            *self.start.parameters(),
            *self.encoder.parameters(),
            *self.joint.parameters(),
        ]
        dec = [self.offset, *self.reader.parameters(), *self.price.parameters()]
        return enc, dec, list(self.aux.parameters())

    def encode(self, x, matrices):
        h = torch.cat((x[..., :1], x[..., 1:] - x[..., :1]), -1)
        h = self.start[1](self.start[0](h) + self.last * self.end)
        for block in self.encoder:
            h = block(h, x[..., 3], self.time, self.inside)
        return self.joint.pack(h, matrices)

    def decode(self, c, matrices):
        h = self.joint.unpack(c, matrices) + self.offset[0] + self.last * self.offset[1]
        for block in self.reader:
            y = self.price(h)
            h = block(h, y[..., 0] + y[..., 3], self.time, self.inside)
        y = self.price(h)
        o = y[..., :1] * self.after_first
        return torch.cat((o, y[..., 1:] + o), -1)

    def record(self, x, s):
        m = self.joint.matrices()
        return torch.cat(
            (
                torch.full_like(s[:, None], N),
                torch.full_like(s[:, None], 100.0),
                s[:, None],
                self.encode(x, m),
            ),
            1,
        ).contiguous()

    def restore(self, z):
        assert z.ndim == 2 and z.shape[1] == WIDTH and (z[:, 0] == N).all() and (z[:, 1] == 100).all()
        return self.decode(z[:, 3:], self.joint.matrices()) * z[:, 2, None, None]
