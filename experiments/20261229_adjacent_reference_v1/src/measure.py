"""Training-only losses, a common smooth invertible chart and independent questions."""

import torch
import math
from torch import nn
from checks import ensure
from model import CONTENT

SPANS = (8, 16, 32)
GROUPS = [4 * n for n in SPANS for _ in range(2)]
K = 1 / 3


def chart(t):
    return t + K * t * (t / ((t.square() + 1).sqrt() + 1))


def inv(y):
    w = y + K
    a = K * (w.square() + 1 - K * K).sqrt()
    return torch.where(
        w >= 0, y * ((y + 2 * K) / torch.where(w >= 0, w + a, 1)), (w - a) / (1 - K * K)
    )


def position(q, ref):
    delta = q.flatten(1)[:, :, None] - ref.flatten(1)[:, None, :]
    return delta.sign().mean(-1), delta.abs().mean(-1)


def targets(q):
    return torch.cat([t for n in SPANS for t in position(q[:, -n:], q[:, -n:])], 1)


def remote(q):
    return torch.cat(position(q[:, -8:], q[:, 8:16]), 1)


def standard(y):
    groups = []
    for v in y.split(GROUPS, dim=-1):
        a = v - v.mean(0)
        groups.append(
            a / (a.square().mean().sqrt() * math.sqrt(a.shape[1] * len(GROUPS)))
        )
    return torch.cat(groups, dim=1)


def center(x):
    return x - x.mean(0)


def ridge(x, y, penalty=None):
    x, y = center(x.double()), center(y.double())
    h = x.T @ x / len(x)
    if penalty is None:
        penalty = h.diagonal().mean() * 0.001
    h.diagonal().add_(penalty)
    return torch.linalg.solve(h, x.T @ y / len(x))


def envelope(x, y):
    with torch.no_grad():
        w = ridge(x, y, 0.001)
    res = center(x.double()) @ w - center(y.double())
    return res.square().sum() / len(y) + 0.001 * w.square().sum()


def orth(w):
    q, r = torch.linalg.qr(w)
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


class Axis(nn.Module):
    def __init__(self, n=CONTENT):
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(nn.init.orthogonal_(torch.empty(n, n))) for _ in range(2)]
        )
        self.bias = nn.Parameter(torch.zeros(2, n))

    def matrices(self):
        return [(orth(w), b) for w, b in zip(self.weights, self.bias, strict=True)]

    @staticmethod
    def write(x, mats, linear=False):
        for q, b in mats:
            x = x @ q
            if not linear:
                x = chart(x - b) - chart(-b)
        return x

    @staticmethod
    def restore(z, mats, linear=False):
        for q, b in reversed(mats):
            if not linear:
                z = inv(z + chart(-b)) + b
            z = z @ q.T
        return z

    def forward(self, x):
        return self.write(x, self.matrices())


def train(z, y, seed, arm):
    ensure(arm in ["fixed", "shuffled", "trained"], "arm")
    torch.manual_seed(seed + 60000)
    layer = Axis()
    gen = torch.Generator().manual_seed(seed + 70000)
    if arm == "shuffled":
        perm = torch.randperm(
            len(z), generator=torch.Generator().manual_seed(seed + 80000)
        )
        ids = torch.empty_like(perm)
        ids[perm] = perm.roll(1)
        ensure((ids != torch.arange(len(ids))).all(), "derangement")
        y = y[ids]
    opt = torch.optim.Adam(layer.parameters(), lr=0.003, foreach=False)
    history = []
    import hashlib

    def signature():
        h = hashlib.sha256()
        for v in layer.parameters():
            h.update(v.detach().numpy().tobytes())
        return h.hexdigest()

    before = signature()
    h = hashlib.sha256()
    t = 0
    for epoch in range(32):
        losses = []
        for batch in torch.randperm(len(z), generator=gen).split(1024):
            h.update(batch.numpy().tobytes())
            t += 1
            rate = 0.00015 + 0.5 * (0.003 - 0.00015) * (
                1 + math.cos(math.pi * (t - 1) / 511)
            )
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad(set_to_none=True)
            loss = envelope(layer(z[batch]), y[batch])
            ensure(bool(torch.isfinite(loss)), "nonfinite objective")
            loss.backward()
            ensure(
                all(torch.isfinite(p.grad).all() for p in layer.parameters()),
                "nonfinite gradient",
            )
            if arm != "fixed":
                opt.step()
            losses.append(loss.detach().item())
        history.append(sum(losses) / len(losses))
    after = signature()
    ensure(t == 512 and (after == before) == (arm == "fixed"), "budget or no update")
    return layer, dict(
        init=before, addresses=h.hexdigest(), final=after, steps=t, loss=history
    )
