"""Single-vector price model. Only the objective and update rule are studied."""

import torch as t
from torch.nn import functional as F
from .toy import N, B, loss
from .response import response, META

i = t.arange(N)
age = i[:, None] - i
valid = age >= 0
w = valid * (1 / (i[:, None] + 1) + 1 / (N - i)) / (2 * N)


def align(p):
    return p.reshape(-1, N, N, p.shape[-1])[:, i[:, None], age.clamp_min(0)]


def shape(p):
    o, h, l, c = p.unbind(-1)
    return t.stack((h - t.maximum(o, c), t.minimum(o, c) - l), -1)


def local(p, target):
    u = shape(p) - shape(target)[:, None]
    return (w * u.square().mean(-1)).sum((1, 2)).mean() / META["second_moment"]


def protectors(result, q, a, z):
    # Same hard read and fallback as the unmodified main objective.
    _, ok, h, b = result
    p, backup = align(h), align(b)
    mask = align(ok[..., None])[..., 0]
    scale = t.log(z.norm(dim=-1) / a[:, None]) * 1e4

    def err(x):
        return x + scale[:, :, None, None] - q[:, None]

    eh, eb = err(p), err(backup)

    def score(x, y, m):
        return t.where(m, x.abs() / (1 + x.abs()), 1 + y.abs() / (1 + y.abs()))

    e = score(eh, eb, mask[..., None]).mean(-1)
    d = score(
        eh[..., 3].diff(dim=2), eb[..., 3].diff(dim=2), mask[:, :, 1:] & mask[:, :, :-1]
    )
    # Uniform over evaluated far positions, adjacent changes over every prefix.
    return (
        e[:, age >= N // 2].mean(),
        d[:, valid[:, 1:]].mean(),
        t.where(mask[..., None], p, backup),
    )


def objectives(net, data, sign=None):
    x, q, a = [v[:B] for v in data]
    x = x.detach().requires_grad_(sign is not None)
    z = net[0](x, a)
    r = net[1](z.flatten(0, 1))
    price, length = loss(r, q, a, z)
    far, edge, p = protectors(r, q, a, z)
    objectives = [price + META["beta"] * length, far, edge]
    if sign is not None:
        objectives.extend([response(x, r[2], r[3], r[1], sign), local(p, q)])
    return objectives


def gradients(net, values):
    params = tuple(net.parameters())

    def one(value, last):
        gs = t.autograd.grad(value, params, retain_graph=not last, allow_unused=True)
        return t.cat(
            [
                (g if g is not None else t.zeros_like(p)).flatten()
                for g, p in zip(gs, params)
            ]
        )

    G = t.stack([one(v, j == len(values) - 1) for j, v in enumerate(values)])
    if not t.isfinite(G).all():
        raise ArithmeticError("nonfinite gradient")
    return G


class Step:
    """AdamW proposal including clipping. With decay zero, moments do not use parameter values."""

    def __init__(self, size, steps):
        self.v = t.nn.Parameter(t.zeros(size))
        self.opt = t.optim.AdamW([self.v], lr=0.002, weight_decay=0.0)
        self.lr = t.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, steps, eta_min=0.00005
        )

    @t.no_grad()
    def __call__(self, g):
        self.v.zero_()
        self.v.grad = g.clone()
        t.nn.utils.clip_grad_norm_([self.v], 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.lr.step()
        return self.v.detach().clone()


def guard(base, joint, G):
    """On conflict retain the component of extra motion orthogonal to all three rows."""
    v = (joint - base).double()
    A = F.normalize(G.double(), dim=1, eps=1e-30)
    dot = A @ v
    if not (dot > 0).any():
        return joint, False
    safe = v - A.T @ (t.linalg.pinv(A @ A.T, hermitian=True, rtol=1e-12) @ dot)
    move = base + safe.float()
    if (A @ (move - base).double()).max() > 2e-6 * v.norm() + 1e-8:
        raise ArithmeticError("violated first-order protection")
    return move, True


@t.no_grad()
def assign(net, flat):
    t.nn.utils.vector_to_parameters(flat, net.parameters())


@t.no_grad()
def audit(net, data, origin, proposals):
    # Evaluate alternative moves from the exact same pre-state; no optimizer mutation.
    values = []
    for d in proposals:
        assign(net, origin + d)
        values.append(t.stack(objectives(net, data)))
    assign(net, origin)
    return t.stack(values)
