"""Predeclared independent synthetic histories. No additional fitted readers."""

import torch
from model import N, relative
from network import fold
from skeleton import coeff, detail, lift, centers, hole, logprices
from paths import tape
from quiz import retrieval, episodes, order, level


def turns(v):
    d = v[..., 3].diff(dim=1).sign()
    return d[:, :-1] * (d[:, :-1] * d[:, 1:] < 0)


def stats(y, x):
    err = (y - x).abs()
    pred = turns(y)
    true = turns(x)
    out = dict(
        mae=err.mean().item(),
        p99=err.quantile(0.99).item(),
        high=err[..., 1].mean().item(),
        low=err[..., 2].mean().item(),
        old=err[:, :8].mean().item(),
        recent=err[:, -8:].mean().item(),
        turn_recall=((pred == true) & (true != 0)).sum().item()
        / (true != 0).sum().item(),
        false=((pred != true) & (pred != 0)).float().mean().item(),
        family_mae=err.view(-1, 4, 32, 4).mean((0, 2, 3)).tolist(),
        roots=[],
    )
    for i in range(3):
        e = (y - x).abs()
        out["roots"].append(
            dict(avg=float(e.mean()), peak=float(e.flatten(1).amax(1).mean()))
        )
        y, x = fold(y), fold(x)
    return out


def fixed_wick(net, q):
    pos = torch.arange(512) % N
    at = torch.arange(len(pos))
    src = q[: len(pos)].clone()
    altered = src.clone()
    altered[at, pos, 1] += 0.03
    packed = torch.cat((src, altered))
    xs, _, anchor, s = relative(packed, torch.full((len(packed),), N))
    yhat = torch.cat([net.run(x, t)[0] for x, t in zip(xs.split(128), s.split(128))])
    quote = anchor.double()[:, None, None] * torch.exp(
        yhat.double() * s[:, None, None] / 1e4
    )
    moved = (quote[len(pos) :] - quote[: len(pos)]) / 0.03
    gain = moved[at, pos, 1].clone()
    moved[at, pos, 1] = 0
    return dict(
        wick_gain=float(gain.mean()),
        wick_error=float((gain - 1).abs().mean()),
        wick_spill=float(moved.abs().flatten(1).amax(1).mean()),
    )


def vector(net, x, s):
    result = [net.run(a, b) for a, b in zip(x.split(128), s.split(128))]
    return [torch.cat(t) for t in zip(*result)]


def energy(t, p):
    return float(1 - (t - p).square().sum() / t.square().sum())


def curve(m):
    t = torch.stack([torch.ones(N), torch.arange(N).float()], -1).double()
    return (m.double() - (m.double() @ t @ torch.linalg.pinv(t))).float()


def assess(net):
    q = tape(512, 12001)
    x, _, _, scale = logprices(q)
    y, z = vector(net, x, scale)
    u = net.U
    v = coeff(y, u)
    a, d = net.split(z)
    mats = net.joint.matrices()
    y1 = net.read(z[:1].clone(), mats)
    b = net.render(a, d, mats, condition=a.roll(4, 0))
    alt = net.render(a.roll(4, 0), d, mats)
    maskerr = {}
    for start, w in [(11, 4), (9, 8), (5, 16)]:
        h, s, t = hole(q, start, w)
        yh, _ = vector(net, h, s)
        target = coeff(t - h, u)
        change = coeff(yh - h, u)
        maskerr[w] = dict(
            relative_mse=float(
                (change - target).square().sum() / target.square().sum()
            ),
            abs=float((change - target).abs().mean()),
            input=float(target.abs().mean()),
        )
    m = centers(x)
    r = curve(m)
    e = curve(v @ u.T)

    def frac(t):
        return energy(t, t @ u @ u.T)

    stats0 = stats(y, x)
    stats0.update(fixed_wick(net, episodes(64, 18000, order)))
    swapped, _ = vector(net, x, scale.roll(4, 0))
    stats0.update(
        invalid=float(
            (
                (y[..., 1] < torch.maximum(y[..., 0], y[..., 3]))
                | (y[..., 2] > torch.minimum(y[..., 0], y[..., 3]))
            )
            .float()
            .mean()
        )
    )
    out = dict(
        price=stats0,
        masked=maskerr,
        beta=float(net.beta.tanh()),
        scale_swapped=float((swapped - x).abs().mean()),
        standalone=float((y1 - y[:1]).abs().max()),
        coefficient_max=float((coeff(y, u) - a).abs().max()),
        hollow_error=float((lift(v, u) + detail(y, u) - y).abs().max()),
        shape_mae=float(lift(coeff(y - x, u), u).abs().mean()),
        detail_mae=float(detail(y - x, u).abs().mean()),
        decomposed_mse=[
            float(j.square().mean())
            for j in [y - x, lift(coeff(y - x, u), u), detail(y - x, u)]
        ],
        scale_displacement=float((swapped - y).abs().mean()),
        residual_max=float(coeff(detail(y, u), u).abs().max()),
        condition_cost=float(
            (detail(b - x, u)).abs().mean() / (detail(y - x, u)).abs().mean() - 1
        ),
        switch_error=float((coeff(alt - y, u) - (a.roll(4, 0) - a)).abs().max()),
        raw_fraction=frac(m),
        curve_fraction=frac(r),
        curve_r2=energy(r, e),
        families=[energy(r[i::4], e[i::4]) for i in range(4)],
        geometry={},
    )
    for fn, seed in [(order, 38000), (level, 19000)]:
        w, _, _, ss = logprices(episodes(256, seed, fn))
        _, c = vector(net, w, ss)
        vals = {}
        for name, rep in [
            ("whole", c),
            ("relative", w.flatten(1)),
            ("change", w.diff(dim=1).flatten(1)),
        ]:
            val = retrieval(rep)
            val["episode"] = val["episode"].tolist()
            vals[name] = val
        out["geometry"][fn.__name__] = vals
    return out
