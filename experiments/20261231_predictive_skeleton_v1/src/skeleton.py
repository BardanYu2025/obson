"""A learned time subspace with exclusive output coordinates. Synthetic CPU only."""

import torch
from torch import nn
from model import N, relative
from paths import tape
from network import Screen
from base import ensure

ARMS = "PXMANHLF"
K = 4


def logprices(q):
    return relative(q, torch.full((len(q),), N))


def unit(x):
    w = x.new_ones(N, 4)
    w[0, 0] = 0
    return w / w.norm(dim=-1, keepdim=True)


def centers(x):
    return (x * unit(x)).sum(-1)


def coeff(x, u):
    return centers(x) @ u


def lift(a, u):
    return (a @ u.T).unsqueeze(-1) * unit(a)


def detail(x, u):
    return x - lift(coeff(x, u), u)


def plane(b):
    vals, U = torch.linalg.eigh(b.T @ b)
    return U[:, -K:].flip(1).contiguous(), float(vals[-K:].sum() / vals.sum())


def conditional(x, y):
    # No normalization by any statistic of the missing area. The first open
    # is a known price anchor in both artificial populations.
    pred = torch.empty_like(y)
    for j in range(0, N, 4):
        keep = torch.arange(N) // 4 != j // 4
        beta = torch.linalg.pinv(x[:, keep]) @ x[:, ~keep]
        pred[:, ~keep] = y[:, keep] @ beta
    return pred


def population():
    m = [centers(1e4 * (tape(2048, i) / 10000).log()) for i in (390001, 390002)]
    blind = conditional(*m)
    return plane(blind)[0], plane(m[1])[0]


def hole(q, start, width):
    # Fill using only neighboring closes. Clean labels use visible scale.
    assert 0 < start < start + width < N
    end = start + width
    o = q[:, :1, 0:1]
    raw = 1e4 * (q / o).log()
    left = raw[:, start - 1, 3:4]
    right = raw[:, end, 3:4]
    t = torch.arange(1, width + 1, dtype=q.dtype) / (width + 1)
    line = left + t * (right - left)
    view = raw.clone()
    view[:, start:end] = line[..., None]
    present = torch.ones(N, dtype=torch.bool)
    present[start:end] = False
    s = (
        (view[:, present, 1] - view[:, present, 2]).sum(-1)
        + (view[:, 1:, 0] - view[:, :-1, 3])
        .abs()[:, present[:-1] & present[1:]]
        .sum(-1)
    ) / present.sum()
    s = s.masked_fill(s == 0, 1.0)
    scale = s[:, None, None]
    return (view / scale).float(), s.float(), (raw / scale).float()


def choose(q, j):
    width = (4, 8, 16)[j % 3]
    start = 1 + int(
        torch.randint(
            N - width - 1, (1,), generator=torch.Generator().manual_seed(820000 + j)
        )
    )
    return hole(q, start, width)


class Study(Screen):
    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(()))
        self.adjust = nn.Parameter(torch.zeros(K, K))
        self.arm = "P"

    def groups(self):
        e, d = super().groups()
        return e + [self.beta], d + [self.adjust]

    @torch.no_grad()
    def prepare(self, arm):
        self.arm = arm
        a, p = population()
        u = p if arm == "L" else a
        x, _, _, scale = logprices(tape(2048, 390003))
        z = torch.cat([super(Study, self).forward(h)[1] for h in x.split(128)]).double()
        t = coeff(x.double(), u)
        mu = z.mean(0)
        bias = t.mean(0)
        w = torch.linalg.pinv(z - mu, rtol=1e-4) @ (t - bias)
        v, r = torch.linalg.qr(w)
        ensure(torch.linalg.matrix_rank(r) == K, "singular start")
        for key, val in dict(
            U=u,
            V=v,
            R=r,
            back=torch.linalg.inv(r),
            mu=mu,
            b=bias,
            scale0=scale.median(),
        ).items():
            self.register_buffer(key, val.float())
        return dict(
            condition=float(torch.linalg.cond(r)),
            scale=float(self.scale0),
            overlap=float((a.T @ p).square().sum() / K),
        )

    def encode(self, x, scale, mats):
        factor = 1.0
        if self.arm not in "PN":
            factor = (self.beta.tanh() * (scale / self.scale0).log()).exp()[:, None]
        return self.write(x, mats, True, factor)[0]

    def split(self, z):
        s = (z - self.mu) @ self.V
        d = z - s @ self.V.T
        raw = s @ self.R
        # The refinement cannot erase rank by cancelling the identity.
        delta = self.adjust / (1 + self.adjust.norm())
        a = self.b + raw + raw @ delta
        return a, d

    def render(self, a, d, mats, condition=None):
        # No access to the original record or the input. H removes the only
        # way a sample-specific skeleton reaches detail generation.
        key = a if condition is None else condition
        if self.arm == "F":
            # Strict condition-only control. No input/write-space reinjection.
            h = self.joint.unpack(d, mats) + self.offset[0] + self.last * self.offset[1]
            for block in self.reader:
                t = self.price(h)
                h = self.block(block, h, t[..., 0] + t[..., 3] + key @ self.U.T)
            t = self.price(h)
            o = t[..., :1] * (self.time > self.time[0])[None, :, None]
            fine = torch.cat((o, t[..., 1:] + o), -1)
            return lift(a, self.U) + detail(fine, self.U)
        c = d if self.arm == "H" else d + ((key - self.b) @ self.back) @ self.V.T
        fine = self.readback(c, mats)
        return lift(a, self.U) + detail(fine, self.U)

    def read(self, z, mats):
        if self.arm in "PX":
            return self.readback(z, mats)
        return self.render(*self.split(z), mats)

    def run(self, x, scale):
        mats = self.joint.matrices()
        z = self.encode(x, scale, mats)
        return self.read(z, mats), z

    def masked(self, view, scale, label):
        mats = self.joint.matrices()
        a, _ = self.split(self.encode(view, scale, mats))
        return (lift(a - coeff(label, self.U), self.U)).abs().mean()
