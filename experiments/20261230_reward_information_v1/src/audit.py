"""Full-information reward screen. No weights, policy fitting or future data."""

import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import panel
from base import verify, norm, quiet, ensure, digest, save

WIDTH = (8, 32, 128)
PAY = ("volume", "inventory")
CHEAP = ("clock", "activity", "price")
DRAWS = 12000


def center(a):
    return a - a.mean(axis=1, keepdims=True)


def calc(t, a):
    """t: Beijing minutes + OHLC. a: same bar volume + open/close OI."""
    ensure(t.shape[1:] == (512, 5) and a.shape == (*t.shape[:2], 3), "size")
    x = t[:, :, 1:]
    ensure((x > 0).all(), "positive quotes")
    q = np.log(x.astype("f8"))
    vol = a[:, :, 0].reshape(-1, 16, 32).sum(-1)
    flow = (a[:, :, 2] - a[:, :, 1]).reshape(-1, 16, 32).sum(-1)
    ensure((vol > 0).all(), "zero volume interval")
    amp = q[:, :, 1] - q[:, :, 2]
    amp[:, 1:] += np.abs(q[:, 1:, 0] - q[:, :-1, 3])
    phase = t[:, :, 0] % 1440 * (2 * np.pi / 1440)
    feats = {
        "volume": norm(center(np.sqrt(vol))),
        "inventory": norm(center(flow / vol)),
        "activity": norm(center(np.sqrt(amp.reshape(-1, 16, 32).sum(-1)))),
        "price": norm((q - q[:, :1, :1]).reshape(len(t), -1)),
        "clock": norm(np.column_stack([np.cos(phase), np.sin(phase)])),
    }
    for w in WIDTH:
        d = np.sign(x[:, w - 1 :: w, 3] - x[:, ::w, 0])
        feats[w] = center(d) / np.sqrt(2 * d.shape[1])
    return feats


def dot(x, ids):
    n = len(ids)
    ensure((ids >= 0).all() and ids.max() < len(x) - n, "not gallery")
    return np.concatenate(
        [
            np.einsum("ni,nki->nk", x[-n:][ii], x[ids[ii]])
            for ii in np.array_split(np.arange(n), max(1, (n + 127) // 128))
        ]
    )


def top(x):
    keep = x >= x.max(1, keepdims=True) - 1e-12
    return keep / keep.sum(1, keepdims=True)


def value(p, x):
    return np.sum(p * x, axis=1)


def bounds(r, g, retained=0.95):
    """Exact per-row envelope under a lower constraint on expected reward.

    Intersecting a probability simplex with one halfspace leaves feasible
    vertices and intersections of edges with the bounding hyperplane.
    """
    hi = r.max(1, keepdims=True)
    goal = hi - (1 - retained) * (hi - r.mean(1, keepdims=True))
    delta = r - goal
    valid = delta >= 0
    lower = np.where(valid, g, np.inf).min(1)
    upper = np.where(valid, g, -np.inf).max(1)
    for i in range(r.shape[1]):
        for j in range(r.shape[1]):
            # i valid, j outside, mixture just meeting the reward floor.
            ok = valid[:, i] & ~valid[:, j]
            a = delta[ok, i]
            b = -delta[ok, j]
            mix = (b * g[ok, i] + a * g[ok, j]) / (a + b)
            lower[ok] = np.minimum(lower[ok], mix)
            upper[ok] = np.maximum(upper[ok], mix)
    ensure(np.isfinite(lower + upper).all(), "bad envelope")
    return lower, upper


def profile(x):
    return {"mean": float(x.mean()), "median": float(np.median(x))}


def packet(scores):
    """Separate rewards, independent directional checks and price controls."""
    y = np.mean([scores[w] for w in WIDTH], axis=0)
    base = y.mean(1)
    scores = dict(scores, direction=y)
    out = {}
    for name, z in scores.items():
        if name in WIDTH:
            continue
        p = top(z)
        d = {
            "order": value(p, y) - base,
            "tied": (np.count_nonzero(p, axis=1) > 1).astype(float),
        }
        for k in (*PAY, "activity", *WIDTH):
            d[str(k)] = value(p, scores[k]) - scores[k].mean(1)
        out[name] = d
        if name in PAY:
            lo, hi = bounds(z, y)
            d.update(
                low=lo - base,
                high=hi - base,
                initial_slope=(center(z) * center(y)).mean(1),
                worst_same_reward=np.where(p > 0, y, np.inf).min(1) - base,
            )
    return out


def cell(values, blocks, products, contracts, mask, rng):
    sample = {name: {k: v[mask] for k, v in d.items()} for name, d in values.items()}
    _, g = np.unique(blocks[mask], return_inverse=True)
    b = np.bincount(g)
    eff = float(mask.sum() ** 2 / (b @ b))

    def balanced_mean(labels, x):
        j = np.unique(labels[mask], return_inverse=True)[1]
        return float(np.mean(np.bincount(j, weights=x) / np.bincount(j)))

    def sums(x):
        return np.bincount(g, weights=x)

    counts = rng.multinomial(len(b), np.full(len(b), 1 / len(b)), DRAWS)
    mult = counts / (counts @ b)[:, None]

    def summarize(x):
        m = sums(x)
        # Two-sided, eight primary means. Additional statistics only describe.
        tail = 0.025 / 8
        low, high = np.quantile(mult @ m, [tail, 1 - tail])
        return dict(
            **profile(x),
            product=balanced_mean(products, x),
            contract=balanced_mean(contracts, x),
            time=float((m / b).mean()),
            lo=float(low),
            hi=float(high),
            omit_min=float(((m.sum() - m) / (len(x) - b)).min()),
        )

    report = {}
    for name, d in sample.items():
        record = {
            "mean": {k: float(v.mean()) for k, v in d.items()},
            "order": summarize(d["order"]),
        }
        if name in PAY:
            s = record["order"]
            record["above_activity"] = summarize(
                d["order"] - sample["activity"]["order"]
            )
            record["price_only_fraction"] = {
                c: float(sample[c][name].mean() / d[name].mean())
                if d[name].mean() > 1e-12
                else None
                for c in CHEAP
            }
            record["reward_floor_min"] = summarize(d["low"])
            record["signal"] = bool(
                eff >= 16
                and s["mean"] >= 0.01
                and min(
                    s["product"],
                    s["contract"],
                    s["lo"],
                    s["omit_min"],
                    s["time"],
                    record["above_activity"]["mean"],
                    d["initial_slope"].mean(),
                )
                > 0
                and all(d[str(w)].mean() > 0 for w in WIDTH)
            )
            record["protects"] = bool(
                record["signal"] and record["reward_floor_min"]["mean"] > 0
            )
        report[name] = record
    return dict(
        n=int(mask.sum()),
        blocks=len(b),
        effective=eff,
        products=int(len(np.unique(products[mask]))),
        contracts=int(len(np.unique(contracts[mask]))),
        methods=report,
    )


def main(folder, reserved, output):
    stamp = verify()
    ensure(pa.__version__ == "26.0.1" and np.__version__ == "2.3.3", "dependency")
    tape, src = panel.prices(folder)
    rows, ids, blocks, transfer = panel.groups(tape, src, reserved)
    print("Window identity checked", len(rows), len(ids), flush=True)
    a, n = panel.outcomes(tape, rows)
    print("Verified time, price and external fields for contracts", n, flush=True)
    idx = np.array([r[2] for r in rows])
    parts = []
    calm = []
    for j in np.array_split(np.arange(len(rows)), 64):
        t = tape[idx[j, None] + np.arange(512)]
        parts.append(calc(t, a[j]))
        calm.append(quiet(t[:, :, 1:]))
    del a
    scores = {k: dot(np.concatenate([v[k] for v in parts]), ids) for k in parts[0]}
    ensure(all(np.isfinite(x).all() for x in scores.values()), "finite scores")
    values = packet(scores)
    calm = np.concatenate(calm)[-len(ids) :]
    prods, cids = [np.array([r[k] for r in rows[-len(ids) :]]) for k in (0, 1)]
    rng = np.random.default_rng(2061)
    groups = {}
    for key, ok in [("read", ~transfer), ("transfer", transfer)]:
        for part, keep in [("all", ok), ("quiet", ok & calm)]:
            groups[key + "_" + part] = cell(values, blocks, prods, cids, keep, rng)
    decision = {
        key: all(row["methods"][key]["protects"] for row in groups.values())
        for key in PAY
    }
    save(
        output,
        dict(
            release=stamp,
            panels=groups,
            reward_screen=decision,
            contracts=n,
            addresses=digest(rows),
            gallery=digest(ids.tolist()),
            library_used=len(rows) - len(ids),
            queries=len(ids),
        ),
    )
    print("Reward screen", decision, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
