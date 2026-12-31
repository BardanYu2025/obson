"""Held-out artificial histories, saved-content-only tests and fixed counterfactuals."""

import torch
import torch.nn.functional as F
from paths import batch, raw
from network import fold
from conflict import collisions
from objective import multiscale
from quiz import axial, episodes, level, order, pairs, retrieval
from model import relative, N


def turns(v):
    d = v[..., 3].diff(dim=1).sign()
    return d[:, :-1] * (d[:, :-1] * d[:, 1:] < 0)


def exact_order(y):
    s = y.reshape(-1, 4, 8, 4)
    a = s[..., 1].argmax(-1)
    b = s[..., 2].argmin(-1)
    return (a < b).long() - (a > b).long()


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


def score(v):
    d = retrieval(v)
    d["episode"] = d["episode"].tolist()
    return d


def masks(y, x, t):
    n = len(t)
    a = torch.arange(n)
    d = y[n:] - y[:n]
    true = x[n:] - x[:n]
    expected = (true[a, t, 0] + true[a, t - 1, 3]) * 0.5
    response = torch.stack([d[a, t, 0], d[a, t - 1, 3]], 1)
    ratio = response / expected[:, None]
    d[a, t, 0] = 0
    d[a, t - 1, 3] = 0
    return dict(
        signed=float(ratio.mean()),
        unit_error=float((ratio - 1).abs().mean()),
        off_target=float((d.abs().flatten(1).amax(1) / expected.abs()).mean()),
    )


def label_match(y, fn):
    signs = fn(y.reshape(-1, 4, y.size(1) // 4, 4))
    code = pairs(signs).reshape(-1, 3, 3, 6)
    match = (code[:, 1:, :, None] == code[:, :1, None, :]).all(-1).double()
    prob = torch.where(
        match.sum(-1, keepdim=True) > 0,
        match / match.sum(-1, keepdim=True).clamp_min(1),
        torch.full_like(match, 1 / 3),
    )
    return prob.diagonal(dim1=2, dim2=3).mean().item()


def directions(y):
    a = y[..., 1].argmax(-1)
    b = y[..., 2].argmin(-1)
    return (a < b).long() - (a > b).long()


def midpoint(y):
    h = y.size(2) // 2
    d = y[..., [1, 2]].mean(-1)
    return (d[:, :, :h].mean(-1) - d[:, :, h:].mean(-1)).sign().long()


def exact_result(y, truth):
    return float(
        (pairs(exact_order(y)) == pairs(exact_order(truth))).all(1).float().mean()
    )


def probes(net, arm, name, xx, fn):
    outputs = [net(x, arm) for x in xx.split(180)]
    content = torch.cat([v[2] for v in outputs])
    prices = torch.cat([v[0][-1] for v in outputs])
    co = fold(prices) if arm in "DER" else torch.cat([v[1][-1] for v in outputs])
    # 'collision' shares identical coarse quotes. No fitting and no comparison between episodes.
    p = xx.flatten(1)
    level_simple = pairs(midpoint(xx.reshape(-1, 4, 8, 4)))
    out = dict(
        stored=score(content),
        raw=score(p),
        stored_abs=axial(content),
        raw_abs=axial(p),
        price_rule=label_match(prices, fn),
        segment_rule=label_match(co, fn),
        truth_rule=label_match(xx, fn),
        coarse_rule=label_match(fold(xx), fn),
        cheap=score(level_simple)["avg"],
        mean_offset=score((xx - xx.mean(1, keepdim=True)).flatten(1))["avg"],
        decoded_pairs=exact_result(prices, xx),
    )
    if (
        out["truth_rule"] != 1
        or name == "collision"
        and abs(out["coarse_rule"] - 1 / 3) > 1e-10
    ):
        raise ValueError("bad quiz")
    return out


def fixed_wick(net, arm, q):
    pos = torch.arange(512) % N
    at = torch.arange(len(pos))
    src = q[: len(pos)].clone()
    altered = src.clone()
    altered[at, pos, 1] += 0.03
    packed = torch.cat((src, altered))
    xs, _, anchor, s = relative(packed, torch.full((len(packed),), N))
    yhat = torch.cat([net(x, arm)[0][-1] for x in xs.split(128)])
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


def risk(p, s, x):
    target = fold(x)
    same = (s - target).abs().flatten(1).mean(-1)
    agg = (fold(p) - target).abs().flatten(1).mean(-1)
    e = (p - x).abs().flatten(1).mean(-1)
    return dict(
        price=e.mean().item(),
        coarse=same.mean().item(),
        pooled=agg.mean().item(),
        deeper=multiscale(s, x).item(),
        agreement=(fold(p) - s).abs().mean().item(),
        contradiction=(same > agg).float().mean().item(),
        price_by=e.tolist(),
        segment_by=same.tolist(),
        pooled_by=agg.tolist(),
    )


@torch.no_grad()
def evaluate(net, arm, final):
    net.eval()
    x, t = batch(512, 12001)
    n = len(t)
    a, b, c = net(x, arm)
    y = a[-1]
    use_branch = arm not in "DER"
    seg = b[-1] if use_branch else fold(y)
    result = dict(
        price=stats(y[:n], x[:n]),
        edit=masks(y, x, t),
        gate=net.gates.tanh().abs().mean(1).tolist(),
        content_change=float(
            (F.normalize(c[:n], dim=-1) - F.normalize(c[n:], dim=-1))
            .norm(dim=-1)
            .mean()
        ),
        inconsistent=float(
            (
                (y[:n, :, 1] < y[:n, :, [0, 3]].amax(-1))
                | (y[:n, :, 2] > y[:n, :, [0, 3]].amin(-1))
            )
            .float()
            .mean()
        ),
    )
    if final:
        stages = []
        for p, s in zip(a, b, strict=True):
            stages.append(risk(p[:n], (s if use_branch else fold(p))[:n], x[:n]))
        result["stages"] = stages
        mats = net.joint.matrices()
        outcome = {}
        # Feed back self at exactly the same port instead of a different chart.
        for name in (None, "no_up", "no_down"):
            pa, sb = net.read(c[:n], mats, arm, fix=name)
            outcome[name or "normal"] = risk(
                pa[-1], sb[-1] if use_branch else fold(pa[-1]), x[:n]
            )
        result["repair"] = outcome
        self_y = net.read(c[:1].clone(), mats, arm)
        result["solo_error"] = max(
            (aa[-1][:1] - bb[-1]).abs().max().item()
            for aa, bb in zip((a, b), self_y, strict=True)
        )
    else:
        result["coarse"] = float((seg[:n] - fold(x[:n])).abs().mean())
    q = episodes(256, 18000, order)
    result.update(fixed_wick(net, arm, q))
    result["order"] = probes(net, arm, "order", raw(q), directions)
    if final:
        result["level"] = probes(
            net, arm, "level", raw(episodes(256, 19000, level)), midpoint
        )
        result["collision"] = probes(
            net, arm, "collision", collisions(256, 29000), directions
        )
        result["new"] = probes(
            net, arm, "new", raw(episodes(256, 38000, order)), directions
        )
    net.train()
    return result
