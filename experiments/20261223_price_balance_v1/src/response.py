"""Synthetic stress test of a local derivative objective. No real data."""

import torch as t
import json
from .toy import M as M, maker as maker, draw as draw, build as build
from .toy import (
    N,
    B,
    loss,
    OUT,
)


META = json.loads((OUT.parents[1] / "configs/protocol.json").read_text())


def response(x, hard, backup, ok, sign):
    # Each scalar output has its own independent Rademacher sign.
    count = x.shape[0]
    i = t.arange(N)
    age = i[:, None] - i
    valid = age >= 0
    w = valid * (1 / (i[:, None] + 1) + 1 / (N - i)) / (2 * N)
    pred = t.where(ok[:, :, None], hard, backup)
    pred = pred.reshape(count, N, N, 4)[:, i[:, None], age.clamp_min(0)]
    eps = sign * w.sqrt()[None, :, :, None]
    # dH/du = +1, dL/dl = -1. The open and close do not move.
    tgt = t.stack([eps[:, :, :, 1], -eps[:, :, :, 2]], -1).sum(1)
    vjp = t.autograd.grad((pred * eps).sum(), x, create_graph=True, retain_graph=True)[
        0
    ]
    diff = vjp[:, :, 2:] - tgt
    return diff.square().sum((1, 2)).mean() / 2


def batch(net, data, sign):
    x, q, a = data
    x = x[:B].detach().requires_grad_()
    saved = net[0](x, a[:B])
    result = net[1](saved.flatten(0, 1))
    main, length = loss(result, q[:B], a[:B], saved)
    loc = response(x, result[2], result[3], result[1], sign)
    return main + META["beta"] * length, loc
