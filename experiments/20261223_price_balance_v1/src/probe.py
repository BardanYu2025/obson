import json
import sys
from pathlib import Path
import torch as t
from torch.nn import functional as F
from .toy import (
    build,
    maker,
    draw,
    predict,
    targets,
    fingerprint,
    OUT,
    N,
    SEEDS,
    record,
)


@t.no_grad()
def decode(net, x, a, n, reverse=False):
    e, d = net
    z = e(x[:, :n], a, False)[:, 0].contiguous()
    # No access to prices, masks or lengths while decoding.
    if reverse:
        z = z.roll(len(z) // 2, 0)
    logits, _, pred, _ = d(z)
    valid = logits.argmax(1) == n - 1
    return F.normalize(z, dim=1), pred[:, :n].flip(1), valid


def clean(q):
    o, h, l, c = q.unbind(2)
    return t.stack([o, c, h - t.maximum(o, c), t.minimum(o, c) - l], 2)


def ridge(v, y):
    return predict(v[:128], y[:128], v[128:])


def intervene(net, seed=4401):
    x, q, a = draw(512, maker(seed))
    j = t.arange(len(x)) % N
    i = t.arange(len(x))
    events = []
    for typ, k, f, sign in [("upper", 2, 1, 1), ("lower", 3, 2, -1)]:
        xx = x.clone()
        xx[i, j, k] += 0.5
        _, p, ok = decode(net, x, a, N)
        _, p2, ok2 = decode(net, xx, a, N)
        effect = (p2 - p) * sign
        local = effect[i, j, f].clone()
        effect[i, j, f] = 0.0
        worst = effect.abs().flatten(1).amax(1)
        ok = ok & ok2
        good = ok & (local >= 0.25) & (local <= 0.75) & (worst < 0.25)
        events.append(
            dict(
                field=typ,
                valid=int(ok.sum()),
                count=len(x),
                median_change=local.median().item(),
                median_spill=worst.median().item(),
                localized=good.float().mean().item(),
                by_position=good.view(-1, N).float().mean(0).tolist(),
            )
        )
    return events


def challenge():
    g = maker(4417)
    # Both complete excursions return to zero. Last four occur after both.
    paths = []
    for _ in range(512):
        p = 0.75 + t.rand(1, generator=g)
        u = (0.35 + 0.3 * t.rand(1, generator=g)) * p
        a = [0.0, float(u), float(p), 0.0, 0.0]
        b = [0.0, -float(u), -float(p), 0.0, 0.0]
        lead = int(t.randint(1, 3, (1,), generator=g))
        for left, right in [(a, b), (b, a)]:
            paths.append([0.0] * lead + left + right + [0.0] * (N - lead - 10))
    c = t.tensor(paths)
    o = t.roll(c, 1, 1)
    q = t.stack([o, t.maximum(o, c) + 0.2, t.minimum(o, c) - 0.2, c], 2)
    assert t.equal(q[::2].sort(1).values, q[1::2].sort(1).values)
    return clean(q), q, t.full((len(q),), 100.0)


def both(pred, truth, ok):
    return float(((pred == truth) & ok).view(-1, 2).all(1).float().mean())


@t.no_grad()
def inspect(net):
    net.eval()
    x, q, a = draw(1152, maker(4411))
    v, p, ok = decode(net, x, a, N)
    y = targets(q)
    pred = targets(p)
    direct = ridge(v, y)
    shift = targets(decode(net, x, a, N, True)[1])

    def score(a):
        return ((a - y[128:]) ** 2).mean(0).tolist()

    # Hard length failure receives unit error for all bounded price-derived answers.
    def hard(a):
        return t.where(ok[128:, None], (a[128:] - y[128:]) ** 2, 1.0).mean(0).tolist()

    obs = dict(
        n=1024,
        correct_length=int(ok[128:].sum()),
        decoded=hard(pred),
        linear=score(direct),
        raw_linear=score(ridge(F.normalize(q.flatten(1), dim=1), y)),
        constant=score(y[:128].mean(0)),
        swapped=score(shift[128:]),
    )
    a1, q1, anchor = challenge()
    truth = targets(q1)[:, 0]
    bank = v[:128]
    result = {}
    for n in (12, 16):
        code, p1, ok1 = decode(net, a1, anchor, n)
        got = p1[:, :, 3].argmax(1) < p1[:, :, 3].argmin(1)
        assert t.equal(q1[:, :n, 3].argmax(1) < q1[:, :n, 3].argmin(1), truth.bool())
        row = dict(length=int(ok1.sum()), pair_order=both(got, truth, ok1))
        if n == 16:
            guess = predict(bank, y[:128], code)[:, 0] > 0.5
            row["pair_linear"] = both(guess, truth, t.ones_like(ok1))
            raw = F.normalize(q.flatten(1), dim=1)[:128]
            row["pair_raw"] = both(
                predict(raw, y[:128], F.normalize(q1.flatten(1), dim=1))[:, 0] > 0.5,
                truth,
                t.ones_like(ok1),
            )
        result[n] = row
    obs["contrast"] = result
    obs["shadow"] = intervene(net)
    return obs
