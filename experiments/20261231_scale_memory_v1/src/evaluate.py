"""Held-out artificial histories, saved-content-only tests and fixed counterfactuals."""

import torch
import torch.nn.functional as F
from paths import batch, raw
from network import fold
from objective import branches, change
from quiz import episodes, level, order, pairs, retrieval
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


def raw_error(pred, truth, tail):
    lines = []
    for a, b in zip(pred[1:], truth[1:]):
        lines.append((a - b)[:, a.shape[1] // 2 if tail else 0 :].abs().mean((1, 2)))
    return torch.stack(lines, 1)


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


@torch.no_grad()
def evaluate(net, arm, final):
    net.eval()
    x, target, t = batch(512, 12001)
    n = len(t)
    y, raws, z, c = net(x, arm)
    result = dict(
        price=stats(y[:n], x[:n]),
        edit=masks(y, x, t),
        gate=net.gates.tanh().abs().mean(1).tolist(),
    )
    result["content_change"] = float(
        (F.normalize(c[:n], dim=-1) - F.normalize(c[n:], dim=-1)).norm(dim=-1).mean()
    )
    if raws:
        keep, pred, truth = change(z, raws, target, t)
        result.update(
            raw_mae=branches(raws, target).tolist(),
            early_motion=keep.mean().item(),
            raw_edit=float((pred - truth).abs().mean() / truth.abs().mean()),
            spectrum=net.spectrum(),
        )
        if final:
            result["tail_abs"] = {}
            mats = net.joint.matrices()
            for key in ("none", "all", "far", "mute"):
                _, observed, _, parents = net.read(
                    c[:n], mats, arm[1] in "PF", key, full=arm[1] == "F"
                )
                tail = raw_error(observed, [v[:n] for v in target], True)
                result["tail_abs"][key] = dict(
                    mean=tail.mean(0).tolist(),
                    source=tail.mean(1).tolist(),
                    by_family=tail.reshape(-1, 4, 2).mean((0, 2)).tolist(),
                )
                if key == "none":
                    result["inheritance"] = max(
                        (a - fold(b)).abs().max().item()
                        for a, b in zip(parents, parents[1:])
                    )
                    result["repeat_error"] = (parents[-1] - y[:n]).abs().max().item()
    # Separate test for a local extreme. Use the SAME ordinary grid for all arms.
    q = episodes(256, 18000, order)
    pos = torch.arange(512) % N
    at = torch.arange(len(pos))
    src = q[: len(pos)].clone()
    altered = src.clone()
    altered[at, pos, 1] += 0.03
    packed = torch.cat((src, altered))
    xs, _, anchor, s = relative(packed, torch.full((len(packed),), N))
    yhat = net(xs, arm)[0]
    quote = anchor.double()[:, None, None] * torch.exp(
        yhat.double() * s[:, None, None] / 1e4
    )
    moved = (quote[len(pos) :] - quote[: len(pos)]) / 0.03
    result["wick_gain"] = float(moved[at, pos, 1].mean())
    result["wick_error"] = float((moved[at, pos, 1] - 1).abs().mean())
    moved[at, pos, 1] = 0
    result["wick_spill"] = float(moved.abs().flatten(1).amax(1).mean())
    for name, fn, gen in (("order", order, 18000), ("level", level, 19000)):
        q = episodes(256, gen, fn)
        xx = raw(q)
        outputs = [net(v, arm) for v in xx.split(192)]
        full = torch.cat([d[3] for d in outputs])
        decoded = torch.cat([d[0] for d in outputs])
        exact = exact_order(xx)
        prediction = exact_order(decoded)
        result[name] = dict(
            stored=score(full),
            raw=score(xx.flatten(1)),
            mean_pairs=score(pairs(level(q.reshape(-1, 4, 8, 4)))),
            answer=score(pairs(fn(q.reshape(-1, 4, 8, 4)))),
            decoded_order=float((exact == prediction).float().mean()),
            decoded_pairs=float(
                (pairs(exact) == pairs(prediction)).all(1).float().mean()
            ),
        )
    net.train()
    return result
