"""Forward observations and labels are common, gating only affects the two shifts."""

import torch
from torch.nn import functional as F
from .codec import contrast


def gate(z, active):
    return z if active else z.detach()


def pinball(pred, truth, holes):
    d = truth[..., None] - pred
    score = (d * (d.new_tensor([0.1, 0.5, 0.9]) - (d.detach() < 0).float())).mean(-1)
    return (score * holes).sum(1) / holes.sum(1)


def displacement(x, w):
    # Each withheld chunk starts from its own open. A gap from outside is excluded.
    u = x.reshape(len(x), 512 // w, w, 4)
    return (u[:, :, 1:, 0].sum(2) - u[:, :, 0, 1]) / w**0.5


def missing(net, z, x, holes, w):
    one = pinball(net.distribution(z, 1), x[:, :, 0], holes)
    interval = pinball(net.distribution(z, w), displacement(x, w), holes[:, ::w])
    return (one + interval) * 0.5


def rec(y, x):
    local = F.smooth_l1_loss(y, x)
    r = x[:, :, 0]
    turns = F.smooth_l1_loss(y[:, :, 0].diff(dim=1), r.diff(dim=1))
    e = y[:, :, 0] - r
    walk = e.cumsum(1) / 512**0.5
    offsets = [e.view(len(x), -1, w).sum(-1) / w**0.5 for w in (8, 32, 128)]
    path = sum(F.smooth_l1_loss(v, torch.zeros_like(v)) for v in [walk, *offsets]) / 4
    return 0.65 * local + 0.15 * turns + 0.20 * path


def losses(net, batch, arm):
    codes, x, prev, m, w = batch
    now, old, p, q = net(codes).chunk(4)
    price = rec(net.simple(now), x)
    delta = F.smooth_l1_loss(
        net.edge(gate(now - old, arm >= 1)), torch.cat([prev[:, 0], x[:, -1]], 1)
    )
    blank = missing(
        net, gate(torch.cat([p, q]), arm >= 2), x.repeat(2, 1, 1), torch.cat([~m, m]), w
    ).mean()
    match = contrast(gate(p, arm >= 3), gate(q, arm >= 3))
    return torch.stack([price, delta, blank, match])


def groups(net):
    return [
        list(net.f.parameters()) + list(net.g.parameters()),
        list(net.fast.parameters()),
        list(net.diff.parameters()),
        list(net.blanks.parameters()),
    ]


def profile(net, batch, arm, w):
    terms = losses(net, batch, arm)
    gs = []
    trunk = groups(net)[0]
    for t in (terms * w).unbind():
        v = torch.autograd.grad(t, trunk, retain_graph=True)
        gs.append(torch.cat([g.flatten() for g in v]))
    a = torch.stack(gs)
    return dict(
        norm=a.norm(dim=1).tolist(), cosine=(F.normalize(a) @ F.normalize(a).T).tolist()
    )
