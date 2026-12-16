"""Read only a frozen synthetic state at application time."""

import json
import numpy as np
from scipy.fft import dct, idct
from .candles import ROOT, C

S = json.loads((ROOT / "configs/screen.json").read_text())


def ridge(x, y):
    scale = x.std(axis=0, ddof=1)
    scale = np.where(scale < 1e-7, 1.0, scale)
    z = x / scale
    n, k = z.shape
    if k > n:
        w = z.T @ np.linalg.solve(z @ z.T + C["ridge"] * n * np.eye(n), y)
    else:
        w = np.linalg.solve(z.T @ z + C["ridge"] * n * np.eye(k), z.T @ y)
    return w / scale if w.ndim == 1 else w / scale[:, None]


def slope(z, c):
    return ridge(
        np.diff(z, axis=1).reshape(-1, z.shape[-1]), np.diff(c, axis=1).ravel()
    )


def telescope(z, w, base):
    p = z @ w
    return p - p.mean(axis=1, keepdims=True) + base.mean(axis=1, keepdims=True)


def spectrum(x):
    return dct(x, type=2, axis=1, norm="ortho")


def gains(signal, residual):
    x = spectrum(signal)
    y = spectrum(residual)
    den = (x * x).sum(0)
    gate = np.divide((x * y).sum(0), den, out=np.zeros_like(den), where=den > 1e-14)
    gate[0] = 0.0
    return gate.clip(0.0, 1.0)


def mix(d, g):
    return idct(spectrum(d) * g[None, :], type=2, axis=1, norm="ortho")


def fit(z, base, c):
    w = slope(z, c)
    d = telescope(z, w, base) - base
    err = c - base
    idx = np.random.default_rng(S["permutation_seed"]).permutation(d.shape[1])
    alpha = np.clip((err * d).sum() / max(1e-14, (d * d).sum()), 0.0, 1.0)
    return dict(
        w=w,
        idx=idx,
        ordered=gains(d, err),
        scrambled=gains(d[:, idx], err[:, idx]),
        alpha=alpha,
    )


def apply(m, z, base):
    p = telescope(z, m["w"], base)
    d = p - base
    idx = m["idx"]
    return dict(
        original=base,
        local=p,
        scalar=base + d * m["alpha"],
        scrambled=base + mix(d[:, idx], m["scrambled"])[:, np.argsort(idx)],
        ordered=base + mix(d, m["ordered"]),
    )


def turns(y):
    d = np.diff(y, axis=1)
    a, b = d[:, :-1], d[:, 1:]
    return ((a > 0.5) & (b < -0.5)).astype(int) - ((a < -0.5) & (b > 0.5))


def quality(x, y):
    return float(1.0 - np.square(x - y).sum() / np.square(y).sum())


def describe(close):
    c = close[:, -S["eval_range"] :]
    center = (c.max(1) + c.min(1)) * 0.5
    above = c > center[:, None]
    n = np.arange(1, c.shape[1] + 1)
    longest = (n - np.maximum.accumulate(n * ~above, axis=1)).max(1)
    entries = (above & ~np.pad(above[:, :-1], ((0, 0), (1, 0)))).sum(1)
    return np.stack([np.sign(c.argmin(1) - c.argmax(1)), longest, entries], 1)


def summary(pred, true):
    y = true[:, 0]
    h = pred[:, 0].copy()
    h[np.abs(h) < 1e-9] = 0
    balanced = np.mean([np.mean(0.5 + 0.5 * np.sign(h[y == i]) * i) for i in (-1, 1)])
    return dict(
        first=float(balanced),
        duration=float(np.abs(pred[:, 1] - true[:, 1]).mean()),
        entries=float(np.abs(pred[:, 2] - true[:, 2]).mean()),
    )


def probe(z1, z2, y1, y2):
    def features(z):
        n = S["eval_range"]
        return z[:, -n:].reshape(len(z), 8, n // 8, -1).mean(2).reshape(len(z), -1)

    x, u = features(z1), features(z2)
    a, b = describe(y1), describe(y2)
    w = ridge(x - x.mean(0), a - a.mean(0))
    return summary((u - x.mean(0)) @ w + a.mean(0), b)


def drift(now, old, offset):
    return np.abs(old[:, 1:] - now[:, :-1] - offset[:, None]).mean(1)


def measure(seq, prev, block, reference):
    y, p = block["now"][:, :, -1], block["p"]
    actual, seen, old = turns(y), turns(seq), turns(reference)
    hits = (actual == seen) & (actual != 0)
    before = (actual == old) & (actual != 0)
    false = (old != actual) & (old != 0)
    delta = np.diff(seq, axis=1)
    move = np.diff(y, axis=1)
    rebuilt = p + (seq - p[:, :, 3])[:, :, None]
    q = abs(rebuilt - block["now"])
    edge = drift(seq, prev, block["anchor"])
    gaps = rebuilt[:, 1:, 0] - seq[:, :-1]
    result = dict(
        close_mae=float(q[:, :, 3].mean()),
        four=q.mean((0, 1)).tolist(),
        by_age=[
            float(q[:, sl, :].mean())
            for sl in [slice(448, None), slice(256, 448), slice(0, 256)]
        ],
        p90=float(np.quantile(q, 0.9)),
        move_mae=float(abs(move - delta).mean()),
        move_skill=quality(delta, move),
        overlap=float(edge.mean()),
        gap_mae=float(abs(gaps - (block["now"][:, 1:, 0] - y[:, :-1])).mean()),
        truth=int((actual != 0).sum()),
        signals=int((seen != 0).sum()),
        hits=int(hits.sum()),
        recall=float(hits.sum() / (actual != 0).sum()),
        precision=float(hits.sum() / max(1, (seen != 0).sum())),
        lost=int((before & ~hits).sum()),
        retained=int((before & hits).sum()),
        added=int((hits & ~before).sum()),
        previous_false=int(false.sum()),
        removed_false=int((false & (seen != old)).sum()),
        new_false=int(((seen != 0) & ~hits & (seen != old)).sum()),
        process=summary(describe(seq), describe(y)),
    )
    for name, v in [("peaks", 1), ("troughs", -1)]:
        count = ((seen == v) & (actual == v)).sum()
        result[name] = [
            float(count / max(1, (actual == v).sum())),
            float(count / max(1, (seen == v).sum())),
        ]
    return result, dict(
        close=q[:, :, 3].mean(1),
        change=np.square(delta - move).mean(1),
        stable=edge,
        hits=hits.sum(1),
        forecast=(seen != 0).sum(1),
    )


def ci(x):
    rng = np.random.default_rng(S["bootstrap_seed"])
    values = np.concatenate(
        [
            x[rng.integers(len(x), size=(100, len(x)))].mean(1)
            for _ in range(S["bootstrap"] // 100)
        ]
    )
    return [float(x.mean()), *np.quantile(values, [0.025, 0.975]).tolist()]


def verdict(scores, rows):
    v = scores["ordered"]
    base = scores["original"]
    lower = {
        k: ci(rows[k]["change"] - rows["ordered"]["change"])
        for k in ("scalar", "scrambled", "original")
    }

    def levels(m):
        return m["four"] + m["by_age"] + [m["p90"]]

    gate = dict(
        ordered_all=all(x[1] > 0 for x in lower.values()),
        level=all(
            a <= b * S["mae_limit"]
            for a, b in zip(levels(v), levels(base), strict=True)
        ),
        gap=v["gap_mae"] <= base["gap_mae"] * S["mae_limit"],
        overlap=v["overlap"] <= base["overlap"] * S["mae_limit"],
        move=v["move_skill"] >= base["move_skill"] + S["squared_gain"]
        and v["move_mae"] < base["move_mae"],
        retain=v["retained"] >= max(1, scores["local"]["hits"] * S["recall_fraction"]),
        precision=v["precision"] >= scores["local"]["precision"] - S["precision_loss"],
        process=(
            v["process"]["first"] >= base["process"]["first"] - 0.02
            and all(
                v["process"][k] <= base["process"][k] * S["mae_limit"]
                for k in ["duration", "entries"]
            )
        ),
    )
    return dict(conditions=gate, passed=all(gate.values()), change_mse_paired=lower)
