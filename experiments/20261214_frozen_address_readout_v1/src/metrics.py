"""Every score uses the same target events. Bootstrap entire 512-bar parents."""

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


def stats(yhat, y):
    if yhat.shape != y.shape or not torch.isfinite(yhat).all():
        raise ArithmeticError("readout or target invalid")
    e = (yhat - y).abs()
    c = count(turns(yhat), turns(y))
    d = longest(yhat) - longest(y)
    path = F.pad((yhat - y).cumsum(-1), (1, 0)).abs()
    order_score = (1 + order(y) * order(yhat)).double() / 2
    den = y.abs().mean()
    result = dict(
        **events(c),
        edge_mae=e.mean().item(),
        edge_mse=e.square().mean().item(),
        zero_mae=den.item(),
        relative_to_zero=float(e.mean() / den),
        motion_ratio=float(yhat.abs().mean() / den),
        path_mae=path.mean().item(),
        order=order_score.mean().item(),
        duration_mae=d.double().abs().mean().item(),
        direction=((1 + yhat.sign() * y.sign()) * 0.5).mean().item(),
        by_lag={str(k): events(count(turns(yhat, k), turns(y, k))) for k in [4, 16]},
        by_address=[
            dict(
                **events(c[:, j]),
                mae=e[:, j].mean().item(),
                order=order_score[:, j].mean().item(),
            )
            for j in range(y.size(1))
        ],
    )
    # Each parent contributes once; retain counts, numerator and absolute error.
    cluster = torch.cat((c.sum(1), e.mean((1, 2))[:, None]), dim=1)
    return result, cluster


def paired(a, b, cfg):
    x = np.stack([a.numpy(), b.numpy()], axis=1)

    def score(c):
        p, t, h, mae = c.transpose(2, 0, 1)
        f = 2 * h / np.maximum(t + p, 1)
        return np.stack((f[:, 0] - f[:, 1], 1 - mae[:, 0] / mae[:, 1]), axis=1)

    n = len(x)
    rng = np.random.default_rng(cfg["boot_seed"])
    boot = []
    for i in range(0, cfg["boot"], 100):
        idx = rng.integers(n, size=(min(cfg["boot"] - i, 100), n))
        boot.append(score(x[idx].sum(1)))
    lo, hi = np.quantile(np.concatenate(boot, 0), [0.025, 0.975], axis=0)
    actual = score(x.sum(0, keepdims=True))[0]
    return {
        k: dict(delta=float(actual[j]), ci95=[float(lo[j]), float(hi[j])])
        for j, k in enumerate(["f1_gain", "mae_reduction"])
    }


def verdict(rows, cfg):
    g = cfg["gates"]
    decisions = {}
    for name, v in rows.items():
        r = v["scores"]
        p = v["paired"]
        q, s, h = r["query"], r["state"], r["local"]
        possible = v["sensitivity"]["feasible"]
        addr = s["f1"] - v["controls"]["wrong_address"]["f1"] >= g["old_address_gap"]
        pair = s["missed"] < q["missed"] and s["extra"] < q["extra"]
        quality = (
            pair
            and p["f1_gain"]["delta"] >= g["f1"]
            and p["f1_gain"]["ci95"][0] > 0
            and p["mae_reduction"]["delta"] >= -g["mae_cost"]
        )
        loss = (
            p["mae_reduction"]["delta"] >= g["mae_gain"]
            and p["mae_reduction"]["ci95"][0] > 0
        )
        decisions[name] = dict(
            primary=v["arm"] in cfg["primary"],
            feasible=possible,
            address=addr,
            both_errors_down=pair,
            direct_better=possible and addr and quality,
            edge_gain=loss and addr,
            local_gap=h["f1"] - max(q["f1"], s["f1"]) >= g["gap"],
        )
    main = [x for x in decisions.values() if x["primary"]]
    if len(main) != 4:
        raise RuntimeError("primary count")
    return dict(
        runs=decisions,
        all_direct_better=all(x["direct_better"] for x in main),
        all_edge_gain=all(x["edge_gain"] for x in main),
        all_local_gap=all(x["local_gap"] for x in main),
    )
