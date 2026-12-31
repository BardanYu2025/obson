"""All decoders see only one stored content vector. The experiment fixes n=32."""

import torch
from torch import nn
from model import Model, Block, D, N
from refine import merge


def reduce_time(x, m):
    return x.reshape(len(x), m, -1, x.shape[-1]).mean(2)


def update(y, coarse, gate):
    m = coarse.shape[1]
    return y + ((coarse - reduce_time(y, m)) * gate).repeat_interleave(
        y.size(1) // m, 1
    )


ARMS = ("D", "E", "R", "J", "C", "U", "V", "B")


def fold(x):
    return merge(x[:, ::2], x[:, 1::2])


def quote(y):
    # The opening of the first bar is the origin. No future quotes enter the reader.
    o = torch.cat([y[:, :1, :1] * 0, y[:, 1:, :1]], 1)
    return torch.cat((o, o + y[..., 1:]), -1)


def local(y):
    return torch.cat([y[..., :1], y[..., 1:] - y[..., :1]], -1)


class Screen(Model):
    def __init__(self):
        super().__init__()
        self.gates = nn.Parameter(torch.zeros(2, D))
        # Independent segment readout. Its input is the same unpacking of a single content.
        self.order = nn.Linear(D, D, bias=False)
        self.segment = nn.Linear(D, 4)
        self.coarse = nn.ModuleList(Block() for _ in range(2))
        self.up = nn.ModuleList(nn.Linear(4, D, bias=False) for _ in range(2))
        self.down = nn.ModuleList(nn.Linear(4, 2 * D, bias=False) for _ in range(2))
        for m in [*self.up, *self.down]:
            nn.init.zeros_(m.weight)

    def groups(self):
        e, d = super().groups()
        return [
            e + [self.gates],
            d,
            [
                p
                for m in (self.order, self.segment, self.coarse, self.up, self.down)
                for p in m.parameters()
            ],
        ]

    def stem(self):
        return [
            v
            for k, v in self.named_parameters()
            if k.startswith(("encoder.", "joint.", "start.", "end"))
            and not k.endswith("router")
        ]

    def block(self, f, h, price):
        m = h.size(1)
        i = reduce_time(self.time[None, :, None], m).flatten()
        ok = torch.ones_like(price, dtype=torch.bool)
        return f(h, price, i, self.inside[:, :m, :m], ok)

    def write(self, x, mats, multi):
        h = torch.cat((x[..., :1], x[..., 1:] - x[..., :1]), -1)
        h = self.start[1](self.start[0](h) + self.last * self.end)
        local = []
        for j, block in enumerate(self.encoder):
            m = (16, 8)[j]
            y = self.block(block, h, x[..., 3])
            coarse = self.block(block, reduce_time(h, m), x[:, N // m - 1 :: N // m, 3])
            gate = self.gates[j].tanh() * float(multi)
            h = update(y, coarse, gate)
            local.append((y, h))
        c = self.joint.pack(h, mats)
        return c, local

    def p(self, h):
        return quote(self.price(h))

    def s(self, h):
        return quote(self.segment(h))

    def stage(self, h, blocks, head, i):
        v = head(h)
        return self.block(blocks[i], h, v[..., 0] + v[..., 3])

    def loop(self, p, s, arm, fix=None):
        # U transmits bar -> segment, V segment -> bar. B uses both.
        # The comparison at each port is its own prediction, with the same shape.
        a = [self.p(p)]
        b = [self.s(s)]
        for up, down in zip(self.up, self.down, strict=True):
            incoming = fold(a[-1]) if arm in ("U", "B") else b[-1]
            if fix == "no_up":
                incoming = b[-1]
            ds = up(local(incoming))
            if arm in ("C", "U", "V", "B"):
                s = s + ds
            b.append(self.s(s))
            outgoing = b[-1] if arm in ("V", "B") else fold(a[-1])
            if fix == "no_down":
                outgoing = fold(a[-1])
            dp = down(local(outgoing)).reshape_as(p)
            if arm in ("C", "U", "V", "B"):
                p = p + dp
            a.append(self.p(p))
        return p, s, a, b

    def inverse_loop(self, p, s):
        # Only B has this algebraic guarantee. Never used to decode the stored record.
        for up, down in reversed(list(zip(self.up, self.down, strict=True))):
            p = p - down(local(self.s(s))).reshape_as(p)
            s = s - up(local(fold(self.p(p))))
        return p, s

    def read(self, c, mats, arm, fix=None):
        if arm not in ARMS or fix not in (None, "no_up", "no_down"):
            raise ValueError("unknown group or intervention")
        h = self.joint.unpack(c, mats)
        p = h + self.offset[0] + self.last * self.offset[1]
        left, right = h[:, ::2], h[:, 1::2]
        s = (left + right) * 0.5 + self.order((left - right) * 0.5)
        p = self.stage(p, self.reader, self.price, 0)
        s = self.stage(s, self.coarse, self.segment, 0)
        p, s, a, b = self.loop(p, s, arm, fix)
        a.append(self.p(self.stage(p, self.reader, self.price, 1)))
        b.append(self.s(self.stage(s, self.coarse, self.segment, 1)))
        return a, b

    def forward(self, x, arm):
        mats = self.joint.matrices()
        c, _ = self.write(x, mats, True)
        a, b = self.read(c, mats, arm)
        return a, b, c
