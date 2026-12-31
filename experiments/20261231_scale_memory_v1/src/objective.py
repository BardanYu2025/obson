"""Coordinate protection, unclipped additions and scale-specific edit losses."""

import torch
from network import CUTS
from model import N


def leaf(y, x):
    e = y - x
    return (e.abs().sum() + (e[..., 1:] - e[..., :1]).abs().sum()) / (
        len(y) * (7 * N - 1)
    )


def branches(pred, target):
    v = [(s - t).abs() for s, t in zip(pred, target)]
    return torch.stack((v[0].flatten(1)[:, 1:].mean(), v[1].mean(), v[2].mean()))


def select_delta(layers, t):
    n = len(t)
    a = torch.arange(n)
    # Left source and matched modification are both independent forward passes.
    middle, leaf = layers[1:]
    u = middle[n:] - middle[:n]
    v = leaf[n:] - leaf[:n]
    return torch.where((t % 2 == 0)[:, None], u[a, t // 4, :2], v[a, t // 2, :2])


def change(coords, raws, truth, t):
    d = coords[len(t) :] - coords[: len(t)]
    length = torch.where(t % 2 == 0, CUTS[1], CUTS[2])
    prev = d * (torch.arange(coords.shape[-1])[None, :] < length[:, None])
    predicted = select_delta(raws, t)
    label = select_delta(truth, t)
    return prev.norm(dim=-1), predicted, label


def tasks(net, batch, arm):
    x, truth, t = batch
    y, raws, q, c = net(x, arm)
    p = leaf(y, x)
    if not raws:
        return [p]
    keep, predict, true = change(q, raws, truth, t)
    return [p, branches(raws, truth).mean(), keep.mean(), (predict - true).abs().mean()]


def audit(net, batch, arm):
    ps = net.stem()
    terms = tasks(net, batch, arm)
    g = torch.stack(
        [
            torch.cat(
                [a.flatten() for a in torch.autograd.grad(term, ps, retain_graph=True)]
            )
            for term in terms
        ]
    )
    norms = g.norm(dim=1)
    if not torch.isfinite(g).all() or norms.min() <= 0:
        raise ValueError("no shared gradient")
    unit = g / norms[:, None]
    return dict(
        loss=[float(t.detach()) for t in terms],
        norms=norms.tolist(),
        cosine=(unit @ unit.T).tolist(),
    )
