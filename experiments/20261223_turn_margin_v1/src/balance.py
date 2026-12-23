"""Single-vector price model. Only the objective and update rule are studied."""

import torch as t
from .toy import N

i = t.arange(N)
age = i[:, None] - i
valid = age >= 0
w = valid * (1 / (i[:, None] + 1) + 1 / (N - i)) / (2 * N)


def align(p):
    return p.reshape(-1, N, N, p.shape[-1])[:, i[:, None], age.clamp_min(0)]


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


@t.no_grad()
def assign(net, flat):
    t.nn.utils.vector_to_parameters(flat, net.parameters())
