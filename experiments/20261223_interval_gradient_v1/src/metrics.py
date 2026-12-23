"""All probes consume saved content. Parameters for these probes are never fed back."""

import torch
from .series import N, walks, probes, special, order, targets
from .identity import CFG


def avg(x):
    return x.double().mean().item()


def solve(u, v, y):
    # Dual ridge with an intercept. Penalty invariant to a scalar rescaling of content.
    u, v, y = u.double(), v.double(), y.double()
    a = u.mean(0)
    u = u - a
    k = u @ u.T
    penalty = k.diag().mean() * CFG["ridge"]
    if not penalty > 0:
        raise ValueError("collapsed representation")
    k.diagonal().add_(penalty)
    return y.mean(0) + (v - a) @ u.T @ torch.linalg.solve(k, y - y.mean(0))


def balanced(y, r):
    return 0.5 * sum(avg(r[y == k].sign() == k) for k in (1, -1))


def transfer(u, v, cal, x):
    yc, yt = probes(cal).double(), probes(x).double()
    pred = solve(u, v, yc)
    residual = (yt - pred).square().sum(0)
    baseline = (yt - yc.mean(0)).square().sum(0)
    assert baseline.min() > 0
    scores = (residual / baseline).split([2 * (N - s + 1) for s in CFG["unseen"]])
    a, b = order(cal)
    y, valid = order(x)
    assert (
        min(
            int((k[mask] == s).sum())
            for k, mask in [(a, b), (y, valid)]
            for s in [1, -1]
        )
        > 50
    )
    po = solve(u[b], v[valid], a[b, None])[:, 0]
    return dict(
        nmse=[avg(s) for s in scores],
        order=balanced(y[valid], po),
        order_fit=int(b.sum()),
        order_count=int(valid.sum()),
    )


def turns(c):
    a, b = c[:, 1:-1] - c[:, :-2], c[:, 1:-1] - c[:, 2:]
    return (a * b > 0).float() * a.sign()


def details(x, out):
    t = turns(x[:, :, 3])
    p = turns(out[:, :, 3])
    e = (out - x).abs()
    diffs = out[:, :, 3].diff(dim=1)
    same = x[:, :, 3].diff(dim=1) == 0
    assert e[:, 0, 0].max() == 0
    return dict(
        mae=avg(e.flatten(1)[:, 1:]),
        far=avg(e[:, :8].flatten(1)[:, 1:]),
        near=avg(e[:, -8:]),
        p95=float(e.flatten(1)[:, 1:].quantile(0.95)),
        recall=avg(p[t != 0] == t[t != 0]),
        false_turn=avg(p[t == 0] != 0),
        tie_break=avg(diffs[same].abs() > 0.5),
        strict_tie_break=avg(diffs[same] != 0),
    )


def saved(model, x):
    # Materialize exactly the CPU FP32 state, independent of any live activation.
    return (
        torch.cat([model.encode(b) for b in x.split(32)]).detach().clone().contiguous()
    )


def answer(model, z):
    return torch.cat([model.decode(b) for b in z.split(32)])


def wick(model, x, out):
    metrics = {}
    rows = torch.arange(len(x))
    pos = rows % N
    for name, field, s in [("upper", 1, 1), ("lower", 2, -1)]:
        y = x.clone()
        y[rows, pos, field] += s * 2
        d = answer(model, saved(model, y)) - out
        r = s * d[rows, pos, field] / 2
        d[rows, pos, field] = 0
        metrics[name] = dict(
            response_error=avg((r - 1).abs()),
            mean_response=avg(r),
            outside_peak=avg(d.abs().flatten(1).amax(1) / 2),
        )
    return metrics


def corners(model):
    x, sides, i, j = special(7000020, CFG["panels"], True, True)
    assert ((i % 2) != (j % 2)).all()
    truth = targets(x, CFG["spans"])[:, -2:].reshape(len(i), 8, 2)[
        torch.arange(len(i)), :, sides
    ]
    assert (truth == torch.tensor([0, 0, 2, 0] * 2)).all()
    z = saved(model, x)
    y = model.questions(z[:, 2:])[:, -2:].reshape(len(i), 8, 2)[
        torch.arange(len(i)), :, sides
    ]
    decoded = targets(answer(model, z), [N]).reshape(len(i), 8, 2)[
        torch.arange(len(i)), :, sides
    ]
    res = {}
    for sid, name in enumerate(["high", "low"]):
        a = y[sides == sid, :4]
        orig = truth[sides == sid, :4]
        change = a[:, 0] - a[:, 1] - a[:, 2] + a[:, 3]
        d = decoded[sides == sid, :4]
        d_mix = d[:, 0] - d[:, 1] - d[:, 2] + d[:, 3]
        res[name] = dict(
            decoded_mixed=avg(-d_mix / 2),
            decoded_mixed_error=avg((d_mix / 2 + 1).abs()),
            decoded_mae=avg((d - orig).abs() / 2),
            count=len(a),
            mae=avg((a - orig).abs() / 2),
            mixed=avg(-change / 2),
            mixed_error=avg((change / 2 + 1).abs()),
            nuisance=avg((a - y[sides == sid, 4:]).abs() / 2),
        )
    return res


def panel():
    n = CFG["probe_rows"]
    return walks(7000000, n), walks(7000001, n)


def baselines():
    cal, x = panel()
    return {
        name: transfer(cal[:, -n:].flatten(1), x[:, -n:].flatten(1), cal, x)
        for name, n in [("raw", N), ("recent", 8)]
    }


@torch.no_grad()
def evaluate(model):
    cal, x = panel()
    u, z = saved(model, cal), saved(model, x)
    out = answer(model, z)
    q = targets(x, CFG["spans"])
    ref = targets(cal, CFG["spans"])
    r = model.questions(z[:, 2:])
    assert (
        (out[:, :, 1] >= torch.maximum(out[:, :, 0], out[:, :, 3]))
        & (out[:, :, 2] <= torch.minimum(out[:, :, 0], out[:, :, 3]))
    ).all()
    return dict(
        price=details(x, out),
        rounded=details(x, out.round()),
        tick_exact_bar=avg((out.round() == x).all(2)),
        wicks=wick(model, x, out),
        corners=corners(model),
        taught_nmse=avg((r - q).square().sum(0) / (q - ref.mean(0)).square().sum(0)),
        transfer=transfer(u[:, 2:], z[:, 2:], cal, x),
    )
