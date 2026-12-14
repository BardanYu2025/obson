"""Same parent across models. Whole stretches are the resampling unit."""

import torch
import numpy as np
from torch.nn import functional as F


def turns(d, lag=1):
    c = F.pad(d.cumsum(-1), (1, 0))
    r = c[..., lag:] - c[..., :-lag]
    left, right = r[..., :-lag], r[..., lag:]
    return torch.where(left * right < 0, left.sign(), 0.0)


def order(d):
    c = F.pad(d.cumsum(-1), (1, 0))
    detrended = c - c[..., -1:] * torch.linspace(0, 1, c.size(-1), dtype=c.dtype)
    return (detrended.argmax(-1) - detrended.argmin(-1)).sign()


def longest(d):
    # Longest uninterrupted run in one direction, in edges. A zero breaks a run.
    i = torch.arange(1, d.size(-1) + 1)
    restart = F.pad(d[..., :-1], (1, 0)) * d <= 0
    prev = torch.where(restart, i - 1, 0).cummax(-1).values
    return torch.where(d != 0, i - prev, 0).amax(-1)


def count(pred, true):
    p = (pred != 0).sum(-1)
    t = (true != 0).sum(-1)
    h = ((pred == true) & (true != 0)).sum(-1)
    return torch.stack([p, t, h], -1).double()


def events(c):
    p, t, h = c.reshape(-1, 3).sum(0).tolist()
    return dict(
        predicted=int(p),
        actual=int(t),
        correct=int(h),
        missed=int(t - h),
        extra=int(p - h),
        precision=h / max(p, 1),
        recall=h / max(t, 1),
        f1=2 * h / max(p + t, 1),
    )


def block(d):
    return F.pad(d.cumsum(-1), (1, 0)).reshape(-1, 8, 64).diff(dim=-1)


def score(pred, y):
    if pred.shape != y.shape or not torch.isfinite(pred).all():
        raise ValueError("bad predictions")
    a, b = pred.double(), y.double()
    e = (a - b).abs()
    t, u = block(a), block(b)
    c = count(turns(a), turns(b))
    p0, p1 = turns(a), turns(b)
    order_score = ((1 + order(t) * order(u)) * 0.5).double()
    info = dict(
        **events(c),
        mae=float(e.mean()),
        mse=float(e.square().mean()),
        motion=float(a.abs().sum() / b.abs().sum()),
        direction=float(((1 + a.sign() * b.sign()) * 0.5).mean()),
        order=float(order_score.mean()),
        duration=float((longest(t) - longest(u)).double().abs().mean()),
        grouped=events(count(turns(t), turns(u))),
        by_lag={str(k): events(count(turns(a, k), turns(b, k))) for k in (4, 16)},
        by_age=[
            events(count(j, k))
            for j, k in zip(p0.tensor_split(4, 1), p1.tensor_split(4, 1), strict=True)
        ],
        tail_mae=float(torch.quantile(e.mean(1), 0.95)),
    )
    return info, torch.cat([c, e.mean(1, keepdim=True)], dim=1)


def stability(predictions):
    # In the intersection of nine 512-close windows there are 504 closes, 502 centers.
    labels = torch.stack(
        [turns(p.double())[:, 8 - i : 510 - i] for i, p in enumerate(predictions)]
    )
    return (labels[1:] != labels[:-1]).double().mean().item()


def compare(a, b, groups, cfg):
    x = np.stack([np.array(groups[a]), np.array(groups[b])], axis=1)

    def delta(c):
        p, t, h, mae = c.transpose(2, 0, 1)
        f = 2 * h / np.maximum(p + t, 1)
        return np.stack([f[:, 0] - f[:, 1], 1 - mae[:, 0] / mae[:, 1]], axis=1)

    # Same 2,000 parent resamples for every paired comparison.
    rng = np.random.default_rng(cfg["boot_seed"])
    v = []
    for i in range(0, cfg["boot"], 100):
        j = rng.integers(len(x), size=(min(100, cfg["boot"] - i), len(x)))
        v.append(delta(x[j].sum(1)))
    lo, hi = np.quantile(np.concatenate(v), [0.025, 0.975], axis=0)
    d = delta(x.sum(0, keepdims=True))[0]
    return dict(
        f1_gain=float(d[0]),
        mae_reduction=float(d[1]),
        f1_interval=[float(lo[0]), float(hi[0])],
        mae_interval=[float(lo[1]), float(hi[1])],
    )


def judge(rows, groups, cfg):
    checks = {}
    g = cfg["thresholds"]
    for seed in cfg["seeds"]:
        checks[str(seed)] = {}
        for arm, comparison, key in [
            ("split_fixed", "plain_fixed", "split"),
            ("split_adaptive", "split_fixed", "allocation"),
            ("split_adaptive", "low", "low"),
            ("split_adaptive", "cell", "cell"),
        ]:
            a = f"{seed}-{arm}"
            b = comparison if comparison in ["low", "cell"] else f"{seed}-{comparison}"
            x, y = rows[a], rows[b]
            v = compare(a, b, groups, cfg)
            protect = dict(
                order=x["order"] >= y["order"] - g["guard"],
                lag4=x["by_lag"]["4"]["f1"] >= y["by_lag"]["4"]["f1"] - g["guard"],
                lag16=x["by_lag"]["16"]["f1"] >= y["by_lag"]["16"]["f1"] - g["guard"],
                stability=x["flip"] <= y["flip"] + g["flip"],
            )
            fewer = x["missed"] < y["missed"] and x["extra"] < y["extra"]
            turn = (
                v["f1_gain"] >= g["main_gain"]
                and v["f1_interval"][0] > 0
                and fewer
                and v["mae_reduction"] >= -g["guard"]
            )
            resource = (
                v["mae_reduction"] >= g["adaptive_mae"]
                and v["mae_interval"][0] > 0
                and v["f1_gain"] >= -g["adaptive_f1"]
            )
            checks[str(seed)][key] = dict(
                **v,
                protect=protect,
                fewer=fewer,
                turn=turn,
                resource=resource,
                passed=all(protect.values())
                and (resource if key == "allocation" else turn),
            )
    return dict(
        checks=checks,
        across_seeds={
            k: all(r[k]["passed"] for r in checks.values())
            for k in ["split", "allocation", "low", "cell"]
        },
    )
