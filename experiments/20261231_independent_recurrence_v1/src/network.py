"""All decoders see only one stored content vector. The experiment fixes n=32."""

import torch
from torch import nn
from model import Model, D, N
from refine import merge


def reduce_time(x, m):
    return x.reshape(len(x), m, -1, x.shape[-1]).mean(2)


def update(y, coarse, gate):
    m = coarse.shape[1]
    return y + ((coarse - reduce_time(y, m)) * gate).repeat_interleave(
        y.size(1) // m, 1
    )


def fold(x):
    return merge(x[:, ::2], x[:, 1::2])


class Screen(Model):
    def __init__(self):
        super().__init__()
        self.gates = nn.Parameter(torch.zeros(2, D))

    def groups(self):
        e, d = super().groups()
        return e + [self.gates], d

    def block(self, f, h, price):
        m = h.size(1)
        i = reduce_time(self.time[None, :, None], m).flatten()
        ok = torch.ones_like(price, dtype=torch.bool)
        return f(h, price, i, self.inside[:, :m, :m], ok)

    def write(self, x, mats, multi=True, factor=1.0):
        h = torch.cat((x[..., :1], x[..., 1:] - x[..., :1]), -1)
        h = self.start[1](self.start[0](h) + self.last * self.end)
        local = []
        for j, block in enumerate(self.encoder):
            m = (16, 8)[j]
            p = x[..., 3] * factor
            y = self.block(block, h, p)
            coarse = self.block(block, reduce_time(h, m), p[:, N // m - 1 :: N // m])
            gate = self.gates[j].tanh() * float(multi)
            h = update(y, coarse, gate)
            local.append((y, h))
        c = self.joint.pack(h, mats)
        return c, local

    def readback(self, c, mats):
        return self.decode(c, mats, torch.ones((len(c), N), dtype=torch.bool))

    def forward(self, x):
        mats = self.joint.matrices()
        c, _ = self.write(x, mats, True)
        return self.readback(c, mats), c
