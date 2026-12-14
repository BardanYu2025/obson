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


def compare(first, other, cfg):
    # Per independent parent: predicted, true, hits, edge MAE.
    q = np.stack([first.numpy(), other.numpy()], axis=1)

    def contrast(s):
        p, t, h, err = s.transpose(2, 0, 1)
        f = 2 * h / np.maximum(p + t, 1.0)
        return np.stack([f[:, 0] - f[:, 1], err[:, 0] / err[:, 1] - 1], axis=1)

    rng = np.random.default_rng(cfg["boot_seed"])
    dist = []
    for i in range(0, cfg["boot"], 100):
        j = rng.integers(len(q), size=(min(cfg["boot"] - i, 100), len(q)))
        dist.append(contrast(q[j].sum(1)))
    low, high = np.quantile(np.concatenate(dist), [0.025, 0.975], axis=0)
    return dict(
        delta=contrast(q.sum(0, keepdims=True))[0].tolist(),
        ci95=np.stack([low, high], 1).tolist(),
    )


def outer(a, b):
    return {
        k: events(count(a[:, sl], b[:, sl]))
        for k, sl in (
            ("early", slice(0, 8)),
            ("inside", slice(8, -8)),
            ("recent", slice(-8, None)),
        )
    }


def rolling(labels, truth, far):
    # At shift t, label column j describes absolute close t+1+j.
    lab = torch.stack(labels)
    adjacent = lab[1:, :, :-1] != lab[:-1, :, 1:]

    def rate(x):
        return x.double().mean().item()

    baseline = lab[0]
    relative = [
        rate(lab[t, :, : 510 - t] != baseline[:, t:]) for t in range(1, len(lab))
    ]
    c = count(lab, truth)
    by_view = [events(k)["f1"] for k in c]
    return dict(
        adjacent=rate(adjacent),
        first=rate(adjacent[:, :, :8]),
        last=rate(adjacent[:, :, -8:]),
        interior=rate(adjacent[:, :, 8:-8]),
        per_parent=adjacent.double().mean((0, 2)).tolist(),
        versus_start=relative,
        far=rate(far[:, :-64] != baseline[:, 64:]),
        by_view=by_view,
        f1=events(c)["f1"],
        per_parent_events=c.sum(0).tolist(),
    )


def contrast_shift(a, b, cfg):
    arr = np.array([a["per_parent"], b["per_parent"]]).T
    if arr[:, 1].sum() <= 0:
        raise ValueError("zero comparator turnover")
    rng = np.random.default_rng(cfg["boot_seed"])
    size = len(arr)
    ids = rng.integers(size, size=(cfg["boot"], size))
    means = arr[ids].mean(1)
    return dict(
        reduction=1 - a["adjacent"] / b["adjacent"],
        paired_ci95=np.quantile(1 - means[:, 0] / means[:, 1], [0.025, 0.975]).tolist(),
    )


def judge(rows, cfg):
    g = cfg["limits"]
    per = {}
    for key, result in rows.items():
        if key == "low":
            continue
        a, b = result["anchor"], result["legacy"]
        fixed, drift, old = (
            result["slide"]["anchor"],
            result["slide"]["drift"],
            result["slide"]["legacy"],
        )
        change = contrast_shift(fixed, drift, cfg)
        movement = dict(
            low=fixed["adjacent"] <= g["flip"],
            relative=change["paired_ci95"][0] >= g["relative"],
            far=fixed["far"] <= g["far"],
            ends=max(fixed["first"], fixed["last"]) <= g["outer_flip"],
        )
        protection = dict(
            turn=result["paired"]["ci95"][0][0] >= -g["protect"],
            mae=result["paired"]["delta"][1] <= g["cost"],
            sliding_quality=fixed["f1"] >= max(drift["f1"], old["f1"]) - g["protect"],
            order=a["order"] >= b["order"] - g["protect"],
            lag4=a["by_lag"]["4"]["f1"] >= b["by_lag"]["4"]["f1"] - g["protect"],
            lag16=a["by_lag"]["16"]["f1"] >= b["by_lag"]["16"]["f1"] - g["protect"],
            early=a["outer"]["early"]["f1"] >= b["outer"]["early"]["f1"] - g["edge"],
            recent=a["outer"]["recent"]["f1"] >= b["outer"]["recent"]["f1"] - g["edge"],
        )
        reuse = {
            k: a[k]["f1"] >= b[k]["f1"] - g["independent"] for k in ("raw", "addressed")
        }
        per[key] = dict(
            primary=key.split("-", 1)[1] == cfg["primary"],
            shift=change,
            movement=movement,
            protection=protection,
            stable=all(movement.values()) and all(protection.values()),
            reuse=reuse,
        )
    chosen = [v for v in per.values() if v["primary"]]
    if len(chosen) != 2:
        raise ValueError("need two primary models")
    return dict(
        conditions=per,
        both_stable=all(a["stable"] for a in chosen),
        both_raw=all(a["reuse"]["raw"] for a in chosen),
        both_addressed=all(a["reuse"]["addressed"] for a in chosen),
    )
