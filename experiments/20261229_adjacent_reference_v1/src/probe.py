"""Synthetic linear, conjunctive and composed readouts. No valid mask in a learned readout."""

import torch
from torch.nn import functional as F
from itertools import combinations
from measure import ridge


def fit(fit, truth, query):
    w = ridge(fit, truth)
    return (query.double() - fit.double().mean(0)) @ w + truth.double().mean(0)


def parts(x):
    b = x[:, -24:].reshape(-1, 8, 3, 4)
    a = b[:, :4, :, 1].amax(-1)
    h = b[:, 4:, :, 1].amax(-1)
    l = b[:, 4:, :, 2].amin(-1)
    return torch.cat([a, l, h], 1)


def compose(v):
    a, l, h = v.chunk(3, 1)
    return torch.minimum(a[:, :, None] - l[:, None, :], h[:, None, :] - a[:, :, None])


def boards(truth):
    ii = torch.tensor(list(combinations(range(4), 2)))
    (i, k), (j, l) = [
        q.flatten(0, 1).T for q in torch.broadcast_tensors(ii[:, None], ii[None, :])
    ]

    def select(s):
        return torch.stack([s[:, i, j], s[:, k, l], s[:, i, l], s[:, k, j]], -1)

    signs = select(truth)
    ok = (
        (signs[..., 0] == signs[..., 1])
        & (signs[..., 2] == signs[..., 3])
        & (signs[..., 0] * signs[..., 2] < 0)
    )
    mask = ok.any(1)
    rownum = ok.sum(1)[mask]

    def calc(s):
        def avg(y):
            return (y.double() * ok).sum(1)[mask] / rownum

        yes, no = truth > 0, truth < 0
        p = select(s)
        right = p * signs > 0
        joint = avg(right.all(-1))
        hit = avg(((signs > 0) & right).sum(-1) / 2)
        reject = avg(((signs < 0) & right).sum(-1) / 2)
        margin = (p * signs).sum(-1)
        ordering = avg((margin > 0).double() + 0.5 * (margin == 0).double())
        sep = avg(
            (
                p.masked_fill(signs < 0, torch.inf).amin(-1)
                > p.masked_fill(signs > 0, -torch.inf).amax(-1)
            )
        )
        return dict(
            n=int(mask.sum()),
            combinations=int(ok.sum()),
            balanced=float(
                ((s[yes] > 0).double().mean() + (s[no] < 0).double().mean()) / 2
            ),
            joint=float(joint.mean()),
            hit=float(hit.mean()),
            reject=float(reject.mean()),
            ordering=float(ordering.mean()),
            separable=float(sep.mean()),
        ), joint

    return calc


def bottleneck(x, y, t, seed, steps=384):
    # A common 2x16 affine head. Mean vs minimum is the only change.
    g = torch.Generator().manual_seed(seed + 148002)
    mu = x.mean(0)
    rms = (x - mu).square().mean().sqrt()
    x = (x - mu) / rms
    t = (t - mu) / rms
    w = torch.randn(x.shape[1], 32, generator=g) * 0.01
    init = [w.clone(), torch.zeros(32)]
    out = {}
    for name in ["mean", "min"]:
        wt, bias = [p.clone().requires_grad_(True) for p in init]
        opt = torch.optim.AdamW([wt, bias], lr=0.005, foreach=False)

        def model(u):
            v = (u @ wt + bias).view(-1, 4, 4, 2)
            return v.mean(-1) if name == "mean" else v.amin(-1)

        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x), (y + 1) / 2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[name] = model(t).clone()
            assert torch.isfinite(out[name]).all()
    return out


def centered_rank(v):
    return (
        v
        - v.mean(-1, keepdim=True)
        - v.mean(-2, keepdim=True)
        + v.mean((-2, -1), keepdim=True)
    )
