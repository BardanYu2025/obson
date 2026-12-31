"""Held-out artificial histories, saved-content-only tests and fixed counterfactuals."""

import torch
import torch.nn.functional as F
from paths import batch, raw
from network import fold
from conflict import collisions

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


def probes(net, name, xx, fn):
    outputs = [net(x) for x in xx.split(180)]
    content = torch.cat([v[1] for v in outputs])
    prices = torch.cat([v[0] for v in outputs])
    co = fold(prices)
    four = xx.reshape(-1, 4, 8, 4)
    oc = four[..., [0, 3]]
    first_top = oc.amax(-1).argmax(-1)
    first_low = oc.amin(-1).argmin(-1)
    body_sign = (first_top < first_low).long() - (first_top > first_low).long()
    trend = oc[:, :, :4].mean((2, 3)) - oc[:, :, 4:].mean((2, 3))
    # 'collision' shares identical coarse quotes. No fitting and no comparison between episodes.
    p = xx.flatten(1)
    level_simple = pairs(midpoint(xx.reshape(-1, 4, 8, 4)))
    out = dict(
        stored=score(content),
        body=score(pairs(body_sign))["avg"],
        trend=axial(trend),
        net_move=axial(four[:, :, -1, 3] - four[:, :, 0, 0]),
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


def fixed_wick(net, q):
    pos = torch.arange(512) % N
    at = torch.arange(len(pos))
    src = q[: len(pos)].clone()
    altered = src.clone()
    altered[at, pos, 1] += 0.03
    packed = torch.cat((src, altered))
    xs, _, anchor, s = relative(packed, torch.full((len(packed),), N))
    yhat = torch.cat([net(x)[0] for x in xs.split(128)])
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


@torch.no_grad()
def evaluate(net, final):
    net.eval()
    x, t = batch(512, 12001)
    n = len(t)
    y, c = net(x)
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
        solo = net.readback(c[:1].clone(), net.joint.matrices())
        result["solo_error"] = float((solo - y[:1]).abs().max())
    result["coarse"] = float((fold(y[:n]) - fold(x[:n])).abs().mean())
    q = episodes(256, 18000, order)
    result.update(fixed_wick(net, q))
    result["order"] = probes(net, "order", raw(q), directions)
    if final:
        result["level"] = probes(
            net, "level", raw(episodes(256, 19000, level)), midpoint
        )
        result["collision"] = probes(
            net, "collision", collisions(256, 29000), directions
        )
        result["new"] = probes(net, "new", raw(episodes(256, 38000, order)), directions)
    net.train()
    return result


@torch.no_grad()
def twins_test(net):
    from objective import twins, grid

    def grade(scores):
        top = (scores == scores.amax(-1, keepdim=True)).double()
        by = (top / top.sum(-1, keepdim=True)).diagonal(dim1=-2, dim2=-1).mean((0, 3))
        return dict(
            same=float((by[0, 0] + by[1, 1]) / 2),
            reverse=float((by[1, 0] + by[0, 1]) / 2),
            avg=by.mean().item(),
        )

    n = 128
    x = torch.cat([twins(210000 + i) for i in range(n)])
    c = torch.cat([net(a)[1] for a in x.split(128)])

    def measure(z):
        sims = torch.stack([grid(v.double()) for v in z.chunk(n)])
        v = F.normalize(z.double(), dim=-1).reshape(n, 2, 2, 8, -1)
        a = (v[:, :, 0] + v[:, :, 1]) / 2
        odd = (v[:, :, 0] - v[:, :, 1]) / 2
        ac = (a - a.mean(2, keepdim=True)).square().sum(-1).mean()
        oc = (odd - odd.mean(2, keepdim=True)).square().sum(-1).mean()
        return dict(
            direct=grade(sims),
            absolute=grade(sims.abs()),
            even=float(ac),
            odd=float(oc),
            even_fraction=float(ac / (ac + oc)),
            by_scale=[grade(sims[j::4]) for j in range(4)],
        )

    return dict(
        record=measure(c),
        price=measure(x.flatten(1)),
        increment=measure(x[..., 3] - x[..., 0]),
    )


def mixed_questions():
    """Identical query and candidates. Two independent properties, both balanced."""
    from quiz import sources, CLASSES, reverse

    g = torch.Generator().manual_seed(330001)
    n = 128
    # Random permutation of the second answer key. Query exhausts the 3 x 3 combinations.
    a = torch.cat((torch.arange(3), torch.arange(3).repeat_interleave(3)))
    b = torch.cat((torch.arange(3), torch.arange(3).repeat(3)))
    level_keys = torch.rand(n, 3, generator=g).argsort(1)
    first = CLASSES[a][None] * (2 * torch.randint(0, 2, (n, 12, 1), generator=g) - 1)
    second = CLASSES[level_keys[:, b]] * (
        2 * torch.randint(0, 2, (n, 12, 1), generator=g) - 1
    )
    pool = sources(8000, 330000).flatten(0, 1)
    # Distinct independent eight-bar segments, no reuse or fitting.
    ok = order(pool) == level(pool)
    raw = torch.empty((n, 12, 4, 8, 4), dtype=pool.dtype)
    for congruent in (False, True):
        need = (first == second) == congruent
        raw[need] = pool[ok == congruent][: int(need.sum())]
    raw = torch.where((order(raw) == first)[..., None, None], raw, reverse(raw))
    if not torch.equal(order(raw), first) or not torch.equal(level(raw), second):
        raise ValueError("conflicting construction")
    return raw.reshape(-1, 32, 4), a[3:], b[3:]


def two_scores(x, a, b):
    v = F.normalize(x.double(), dim=-1).reshape(-1, 12, x.size(-1))
    s = v[:, 3:] @ v[:, :3].transpose(-1, -2)

    def credit(u):
        best = (u == u.amax(-1, keepdim=True)).double()
        return best / best.sum(-1, keepdim=True)

    return two_questions(credit(s), a, b)


def two_questions(prob, a, b):
    idx = torch.arange(len(a))
    scores = torch.stack([prob[:, idx, a], prob[:, idx, b]])
    mixed = a != b
    return dict(
        order=float(scores[0].mean()),
        level=float(scores[1].mean()),
        agree=float(scores[:, :, ~mixed].mean()),
        conflict=float(scores[:, :, mixed].mean()),
        mean=float(scores.mean()),
    )


def directed(y, a, b):
    def apply(fn):
        z = pairs(fn(y.reshape(-1, 4, 8, 4))).reshape(-1, 12, 6)
        m = (z[:, 3:, None] == z[:, None, :3]).all(-1).double()
        return torch.where(
            m.sum(-1, keepdim=True) > 0, m / m.sum(-1, keepdim=True).clamp_min(1), 1 / 3
        )

    return dict(
        order=two_questions(apply(directions), a, b)["order"],
        level=two_questions(apply(midpoint), a, b)["level"],
    )


@torch.no_grad()
def shared_test(net):
    q, a, b = mixed_questions()
    x = raw(q)
    vals = [net(s) for s in x.split(128)]
    y, c = (torch.cat(t) for t in zip(*vals, strict=True))
    truth = directed(x, a, b)
    if min(truth.values()) != 1:
        raise ValueError("answer oracle failed")
    return dict(
        stored=two_scores(c, a, b),
        raw=two_scores(x.flatten(1), a, b),
        decoded=directed(y, a, b),
        truth=truth,
    )
