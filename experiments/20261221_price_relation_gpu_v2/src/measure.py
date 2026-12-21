"""Shared post-freeze weak readers. No gradients, no selection on development."""

import numpy as np
from .identity import CFG


def fit(x, y, k):
    # Equal mass for every class, frozen feature standardization and ridge.
    x = np.asarray(x, dtype="f8").reshape(-1, x.shape[-1])
    y = np.asarray(y).ravel()
    ok = y >= 0
    x, y = x[ok], y[ok]
    count = np.bincount(y, minlength=k)
    if len(count) != k or (count == 0).any():
        raise ValueError(("missing calibration class", count))
    w = 1 / (k * count[y])
    mean = w @ x
    sd = np.sqrt(w @ ((x - mean) ** 2)).clip(0.0001)
    z = (x - mean) / sd
    m = z.T * w
    mat = (
        np.linalg.solve(m @ z + CFG["ridge"] * np.eye(z.shape[1]), m @ np.eye(k)[y])
        / sd[:, None]
    )
    return np.vstack((mat, 1.0 / k - mean @ mat))


def apply(x, r):
    return (x.reshape(-1, x.shape[-1]) @ r[:-1] + r[-1]).reshape(*x.shape[:-1], -1)


def tasks(t):
    for j in range(2):
        yield t.y[..., j], 3
    for s in [t.dir, t.order]:
        yield np.where(s == 0, -1, s > 0).astype("i1"), 2


def readers(x, t):
    return [fit(x, y, k) for y, k in tasks(t)]


def avg(x, ok):
    n = ok.reshape(len(x), -1).sum(1)
    a = np.where(ok, x, 0).reshape(len(x), -1).sum(1)
    return np.divide(a, n, out=np.full(len(x), np.nan), where=n > 0)


def metrics(pred, t):
    ans = {}
    natural = np.stack([np.argmax(z, -1) for z in pred[:2]], -1)
    for name, z, (y, k) in zip(
        ("upper", "lower", "direction", "order"), pred, tasks(t)
    ):
        hit = z.argmax(-1) == y
        cols = [avg(hit, y == j) for j in range(k)]
        for j, v in enumerate(cols):
            ans[name + str(j)] = v
        # Keep parent-level numerators separate for the bootstrap.
    for label, which in [("solo", t.solo), ("other", ~t.solo), ("repeat", t.repeated)]:
        for kind in range(3):
            ans[label + str(kind)] = avg(
                natural[..., 0] == t.y[..., 0], which & (t.y[..., 0] == kind)
            )
    ans["quiet"] = avg(natural == 0, t.quiet[..., None] & (t.y == 0))
    for j, name in enumerate(("quiet_up", "quiet_down")):
        ans[name] = avg(natural[..., j] == 0, t.quiet & (t.y[..., j] == 0))
    ans["late"] = avg(natural[:, -1] == t.y[:, -1], np.ones_like(t.y[:, -1], bool))
    return ans


def role_columns():
    return [x + str(i) for x in ["upper", "lower"] for i in range(3)]


def blocks(t):
    _, inv = np.unique(t.p.block, return_inverse=True)
    k = inv.max() + 1
    w = np.random.default_rng(3367).multinomial(
        k, np.full(k, 1 / k), size=CFG["bootstrap"]
    )
    return inv, np.vstack((np.ones(k), w))


def distributions(score, design):
    keys = role_columns() + ["direction0", "direction1", "order0", "order1", "quiet"]
    x = np.column_stack([score[k] for k in keys])
    ix, w = design
    z = np.zeros((w.shape[1], len(keys) * 2))
    np.add.at(z, ix, np.column_stack((np.nan_to_num(x), np.isfinite(x))))
    sums, n = np.split(w @ z, 2, axis=1)
    if (n == 0).any():
        raise ValueError("missing bootstrap support")
    v = sums / n
    return np.column_stack(
        [v[:, :6].mean(1), v[:, 6:8].mean(1), v[:, 8:10].mean(1), v[:, 10]]
    )


def interval(v):
    return np.stack(
        (v[0], *np.quantile(v[1:], [0.005, 0.995], axis=0)), axis=1
    ).tolist()


def group(score, ix):
    def mean(keys):
        xs = [score[k][ix] for k in keys]
        if any(not np.isfinite(a).any() for a in xs):
            return None
        return float(np.mean([np.nanmean(a) for a in xs]))

    return dict(
        role=mean(role_columns()),
        direction=mean(["direction0", "direction1"]),
        order=mean(["order0", "order1"]),
        quiet=mean(["quiet"]),
    )


def detail(score, t, pred):
    p = t.p
    # Price-range strata on a fixed grid in log basis points. No supplied product input.
    strata = []
    move = t.p.q[:, :, 511:, 0].transpose(0, 2, 1)
    for lo, hi in [(0, 5000), (5000, 10000), (10000, 20000), (20000, 2**32)]:
        for sign in [-1, 0, 1]:
            ok = (t.spread >= lo) & (t.spread < hi) & (np.sign(move) == sign)
            y = t.order
            good = pred[3].argmax(-1) == (y > 0)
            n = [int((ok & (y == a)).sum()) for a in (-1, 1)]
            strata.append(
                [
                    lo,
                    sign,
                    n,
                    float(np.mean([good[ok & (y == a)].mean() for a in (-1, 1)]))
                    if min(n) > 0
                    else None,
                ]
            )
    return dict(
        recall={
            k: float(np.nanmean(v)) if np.isfinite(v).any() else None
            for k, v in score.items()
        },
        by_product={str(k): group(score, p.product == k) for k in np.unique(p.product)},
        by_block={str(k): group(score, p.block == k) for k in np.unique(p.block)},
        order_by_range_and_last_sign=strata,
    )


def planning(t, dev):
    # Frozen, non-neural reference variation on a separate set of earlier blocks.
    # Compare two shorter/longer lookbacks on the same questions, never model scores.
    a = []
    for n in (16, 64):
        h = t.p.grid[..., 1]
        low = t.p.grid[..., 2]
        c = t.p.grid[..., 511:, 3]
        out = []
        for j, (u, e) in enumerate(((h, c), (-low, -c))):
            level = np.lib.stride_tricks.sliding_window_view(u, n, axis=-1)[
                ..., 511 - n : -1, :
            ].max(-1)
            y = (e <= level).astype(int) + (u[..., 511:] <= level)
            for k in range(3):
                out.append(avg(y.transpose(0, 2, 1) == k, t.y[..., j] == k))
        a.append(np.stack(out, 1))
    gain = a[0] - a[1]
    # Cluster residuals for the six parent-class ratios, sum to a macro contrast.
    u = np.nan_to_num((gain - np.nanmean(gain, 0)) / np.isfinite(gain).mean(0)).mean(1)
    ids, inv = np.unique(t.p.block, return_inverse=True)
    summed = np.bincount(inv, weights=u)

    def eff(b):
        return len(b) ** 2 / np.sum(np.unique(b, return_counts=True)[1] ** 2)

    se = (
        np.linalg.norm(summed)
        / len(u)
        * np.sqrt(len(ids) / (len(ids) - 1) * eff(t.p.block) / eff(dev.block))
    )
    return dict(
        pairs=len(t.p),
        blocks=len(ids),
        proxy_se=float(se),
        detectable_80pct_99=float((2.576 + 0.842) * se),
        assumption="16 vs 64 bar lookbacks, held time blocks, same cluster noise; not a power guarantee",
    )


def decision(scores, proof, t, physical):
    design = blocks(t)
    draws = {k: distributions(s, design) for k, s in scores.items()}
    comparisons = {
        a + "-" + b: interval(draws[a] - draws[b])
        for a, b in [
            ("D", "C"),
            ("D", "initial"),
            ("B", "A"),
            ("D", "B"),
            ("C", "A"),
            ("D", "segments"),
            ("D", "relative"),
        ]
    }
    comparisons["interaction"] = interval(
        (draws["D"] - draws["C"]) - (draws["B"] - draws["A"])
    )

    def passes(v):
        return bool(
            v[0][0] >= 0.03 and v[0][1] > 0 and min(row[1] for row in v[1:]) >= -0.02
        )

    return dict(
        fields=["role", "direction", "order", "quiet"],
        estimates={k: interval(x) for k, x in draws.items()},
        contrasts=comparisons,
        context_gate=bool(proof["D"].get("context_ok", False)),
        price_protected=physical and all(proof[k]["ok"] for k in CFG["arms"]),
        role_gate=passes(comparisons["D-C"]) and passes(comparisons["D-initial"]),
        no_pair_replication=passes(comparisons["B-A"]),
        pair_quiet_protected=bool(comparisons["D-B"][3][1] >= -0.02),
        fixed_beats=[
            k for k in ["segments", "relative"] if comparisons["D-" + k][0][2] < 0
        ],
    )
