"""Questions generated after saving the records. Independent of network output."""

import numpy as np
import torch
from .tree import write, Reader, prices
from .identity import CFG
from .data import stream, candles


def rival():
    g = stream(CFG["swap"])
    b = 96
    x, t = candles(g, b, 512)
    a = torch.randint(1, 384, (b,), generator=g)
    i = a + torch.randint(3, 28, (b,), generator=g)
    j = a + torch.randint(100, 125, (b,), generator=g)
    m = a + 64
    rows = torch.arange(b)
    top = x[:, :, 1].amax(1) + t[:, 0] * 2
    x[rows, i, 1] = top
    x[rows, j, 1] = top
    x[rows, m, 2] = x[:, :, 2].amin(1) - 2 * t[:, 0]
    y = x.clone()
    x[rows, i, 1] += t[:, 0]
    y[rows, j, 1] += t[:, 0]

    def mirror(v):
        return -v[:, :, [0, 2, 1, 3]]

    u = torch.cat([x, y, mirror(x), mirror(y)])
    return u, t.repeat(4, 1), a.repeat(4).numpy()


def grid():
    g = stream(CFG["eval"])
    x, t = candles(g, 256, 512)
    return x, t


def peak(x):
    return np.stack([x[:, :, 1].argmax(1), x[:, :, 2].argmin(1)], 1)


def eligible(x):
    f = peak(x)
    last = x.shape[1] - 1 - peak(x[:, ::-1])
    return (last[:, 0] < f[:, 1]) | (last[:, 1] < f[:, 0])


def touch(x, limits):
    hit = x[:, :, [1, 2]] * np.array([1, -1]) >= limits[:, None]
    return np.where(hit.any(1), hit.argmax(1), -1)


def detail(v):
    return {
        str(k): int(v.sum()) if k == "sum" else float(np.quantile(v, float(k)))
        for k in ["sum", 0.5, 0.95, 1.0]
    }


def outcome(x, pred, cells, limit):
    h, low = x[:, :, 1], x[:, :, 2]
    b, n = h.shape
    where = np.arange(n)
    dist = []
    for yes, arr in [
        (h == h.max(1, keepdims=True), pred[:, 0]),
        (low == low.min(1, keepdims=True), pred[:, 1]),
    ]:
        dist.append(np.where(yes, abs(where - arr[:, None]), n).min(1))
    dist = np.stack(dist, 1)
    truth = peak(x)
    ok = eligible(x)
    signs = (
        np.sign(np.diff(pred, axis=1))[:, 0] == np.sign(np.diff(truth, axis=1))[:, 0]
    )
    joint = ok & signs & (dist.max(1) <= n // 8)
    return dict(
        n=b,
        eligible=int(ok.sum()),
        order=int((ok & signs).sum()),
        joint=int(joint.sum()),
        exact=int((dist.max(1) == 0).sum()),
        cell=detail(cells),
        fraction=float(cells.mean() / limit.mean()),
    ), joint


def query(raw, tick, rec, zs, w, key, a, n, challenge=False):
    b = len(raw)
    ix = np.arange(b)
    jj = a[:, None] + np.arange(n)
    x, y = raw[ix[:, None], jj], rec[ix[:, None], jj]
    assert (x[:, :, 0] <= x[:, :, 1]).all() and x.shape == y.shape
    # Two exogenous price levels anchored at the first open of the question.
    limits = x[:, 0, 0:1] * np.array([1, -1]) + 3.5 * tick
    true_touch = touch(x, limits)
    scan = 4 * n + 3 + (a == 0).astype(int)
    ok = eligible(x)
    assert ok.any()
    rows = {}
    indicators = {}
    for k in ["init", "mean", "mass", "hard", "scan"]:
        if k == "scan":
            pred = peak(y)
            used = scan
            tp = touch(y, limits)
            accesses = scan
        else:
            z = zs["mean" if k == "mass" else k]
            mode = "mean" if k == "init" else k
            pred = np.zeros((b, 2), int)
            tp = pred.copy()
            used = np.zeros(b, int)
            accesses = used.copy()
            for r in range(b):
                rd = Reader(z[r], w, key, mode)
                pred[r] = rd.locate(a[r], a[r] + n)
                used[r] = rd.used
                if k != "mass":
                    rt = Reader(z[r], w, key, mode)
                    tp[r] = rt.touch(a[r], a[r] + n, limits[r] / float(z[r, 2]))
                    accesses[r] = rt.used
        d, hit = outcome(x, pred, used, scan)
        indicators[k] = hit
        if k != "mass":
            d.update(
                first_both=int((tp == true_touch).all(1).sum()),
                first_cell=detail(accesses),
                first_fraction=float(accesses.mean() / scan.mean()),
                present=int((true_touch >= 0).sum()),
                miss=int(((true_touch >= 0) & (tp < 0)).sum()),
                false=int(((true_touch < 0) & (tp >= 0)).sum()),
                late_or_early=int(
                    ((true_touch >= 0) & (tp >= 0) & (tp != true_touch)).sum()
                ),
            )
        if challenge:
            assert ok.all()
            good = (pred == peak(x)).all(1)
            d["all_four_exact"] = int(good.reshape(4, -1).all(0).sum())
            d["all_four_joint"] = int(hit.reshape(4, -1).all(0).sum())
        rows[k] = d
    # Mismatches with scan can arise from FP32 rounding of internal summaries or repeated extremes.
    diff = indicators["mean"].astype(float) - indicators["init"].astype(float)
    g = np.random.default_rng(CFG["draw"] + n)
    count = np.where(ok)[0]
    ci = (
        np.quantile(
            diff[g.choice(count, size=(4000, len(count)))].mean(1), [0.025, 0.975]
        )
        if not challenge
        else None
    )
    return dict(
        methods=rows,
        ci=None if ci is None else ci.tolist(),
        mean_minus_init=float(diff[ok].mean()),
        mean_vs_hard=float(
            (indicators["mean"].astype(float) - indicators["hard"])[ok].mean()
        ),
    )


def evaluate(p, x, tick, w, key, a=None):
    raw = x.double().numpy()
    tick = tick.double().numpy()
    z = {
        m: write(p, w, np.zeros_like(key) if m == "init" else key, hard=m == "hard")
        for m in ["init", "mean", "hard"]
    }
    state = z["mean"]
    q = prices(state, w) * state[:, 2:3, None]
    for u in z.values():
        assert np.array_equal(prices(u, w), prices(state, w))
    err = abs(q - raw) / tick[:, :, None]
    assert np.isfinite(err).all()
    result = dict(
        price=dict(
            candles=int(err.shape[0] * err.shape[1]),
            hits=int((err.max(2) < 0.5).sum()),
            max=float(err.max()),
            p99=float(np.quantile(err, 0.99)),
        )
    )
    if a is None:
        for n in [64, 128, 512]:
            addr = np.random.default_rng(CFG["eval"] + n).integers(0, 513 - n, len(raw))
            result[str(n)] = query(raw, tick, q, z, w, key, addr, n)
    else:
        assert np.array_equal(
            state[:, 2].reshape(4, -1), np.tile(state[:96, 2], (4, 1))
        )
        for i in (0, 192):
            assert np.all(
                np.sum(raw[i : i + 96] != raw[i + 96 : i + 192], axis=(1, 2)) == 2
            )
        result["128"] = query(raw, tick, q, z, w, key, a, 128, True)
        diff = (q - raw).reshape(4, 96, 512, 4)
        result["price"]["swap_error"] = float(
            (np.abs(diff[::2] - diff[1::2]) / tick[:96, None]).max()
        )
        result["price"]["changed"] = int(
            (state.reshape(4, 96, -1)[::2] != state.reshape(4, 96, -1)[1::2])
            .any(-1)
            .sum()
        )
    return result
