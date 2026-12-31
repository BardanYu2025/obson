"""All decoders see only one stored content vector. The experiment fixes n=32."""

import math
import torch
import torch.nn.functional as F
from torch import nn
from model import Model, N, D, CONTENT
from refine import split, merge

SIZES = (8, 16, 32)
CUTS = (0, *(CONTENT * m // N for m in SIZES))


def reduce_time(x, m):
    return x.reshape(len(x), m, -1, x.shape[-1]).mean(2)


def update(y, coarse, gate):
    m = coarse.shape[1]
    return y + ((coarse - reduce_time(y, m)) * gate).repeat_interleave(
        y.size(1) // m, 1
    )


def reflect(x, rows):
    for v in rows:
        x = x - 2 * (x @ v).unsqueeze(-1) * v
    return x


def first(p):
    o, h, low, c = p.unbind(-1)
    o = F.pad(o[:, 1:], (1, 0))
    return torch.stack(
        (o, torch.maximum(o.maximum(c), h), torch.minimum(o.minimum(c), low), c), -1
    )


def value(a, b):
    return torch.stack((a, b), 2).flatten(1, 2)


class Screen(Model):
    def __init__(self):
        super().__init__()
        self.gates = nn.Parameter(torch.zeros(2, D))
        self.basis = nn.Parameter(torch.randn(3, CONTENT) / math.sqrt(CONTENT))
        self.context = nn.Linear(4, D, bias=False)
        self.root = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 4))

    def groups(self):
        e, d = super().groups()
        return e + [self.gates], d + [
            self.basis,
            *self.context.parameters(),
            *self.root.parameters(),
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

    def pieces(self, c):
        rows = F.normalize(self.basis, dim=-1).unbind()
        u = F.normalize(c, dim=-1)
        q = reflect(u, rows)
        z = torch.stack(
            [F.pad(q[:, a:b], (a, CONTENT - b)) for a, b in zip(CUTS[:-1], CUTS[1:])], 1
        )
        return q, reflect(z, rows[::-1])

    def evidence(self, v, mats, m):
        return reduce_time(self.joint.unpack(v, mats), m) * math.sqrt(N / m)

    def read(self, c, mats, parent, intervene="none", full=False):
        q, parts = self.pieces(c)
        if full:
            parts = F.normalize(c, dim=-1)[:, None, :].expand(-1, 3, -1)
        parts = parts * math.sqrt(CONTENT)
        r = self.root(self.evidence(parts[:, 0], mats, 8) + self.offset[0])
        p = first(r)
        parents = [p]
        raws = [r]
        for j, m in enumerate((8, 16)):
            h = self.evidence(parts[:, j + 1], mats, m) + self.offset[1]
            ctx = p
            if intervene == "far":
                # Score only the LAST half. Roll by a multiple of four
                # so donors stay in the same source family.
                ctx = torch.cat((p[:, : m // 2].roll(4, 0), p[:, m // 2 :]), 1)
            if intervene == "all":
                ctx = p.roll(4, 0)
            if intervene == "mute":
                ctx = p * 0
            ctx = ctx * float(parent)
            h = self.block(self.reader[j], h + self.context(ctx), ctx[..., 3])
            raw = self.price(h)
            raws.append(raw)
            if intervene in ("all", "far", "mute"):
                # Avoid propagating a different parent into the next audit.
                h0 = self.evidence(parts[:, j + 1], mats, m) + self.offset[1]
                true_context = p * float(parent)
                normal = self.block(
                    self.reader[j],
                    h0 + self.context(true_context),
                    true_context[..., 3],
                )
                raw = self.price(normal)
            p = value(*split(p, raw))
            parents.append(p)
        return p, raws, q, parents

    def forward(self, x, arm):
        mats = self.joint.matrices()
        c, _ = self.write(x, mats, arm[0] == "M")
        if arm[1] in "DU":
            valid = torch.ones_like(x[..., 0], dtype=torch.bool)
            dec_in = c if arm[1] == "D" else F.normalize(c, dim=-1) * math.sqrt(CONTENT)
            y = self.decode(dec_in, mats, valid)
            return y, [], None, c
        y, raws, q, _ = self.read(c, mats, arm[1] in "PF", full=arm[1] == "F")
        return y, raws, q, c

    @torch.no_grad()
    def spectrum(self):
        mats = self.joint.matrices()
        rows = F.normalize(self.basis, dim=-1).unbind()
        vec = reflect(torch.eye(CONTENT), rows[::-1])
        stats = []
        for i, m in enumerate((8, 8, 16)):
            a, b = CUTS[i : i + 2]
            flat = self.evidence(vec[a:b], mats, m).flatten(1).double()
            s = torch.linalg.svdvals(flat)
            stats.append(
                dict(
                    rows=b - a,
                    rank=int((s > s[0] * 1e-6).sum()),
                    minimum=float(s[-1]),
                    maximum=float(s[0]),
                    condition=float(s[0] / s[-1]),
                )
            )
        return stats


def fold(x):
    return merge(x[:, ::2], x[:, 1::2])
