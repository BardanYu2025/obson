"""Paired errors and exact-center peak/valley counts, never train on this panel."""

import numpy as np
from .identity import CFG

BANDS = {
    "all": (0, 511),
    "primary": (65, 256),
    "far": (257, 511),
    "recent": (0, 64),
    "last": (0, 0),
}
ROLES = ("old", "price", "locked", "free", "repinned", "flat", "shuffle", "dct")


def turn(x):
    old, new = x[:, :-1, 3], x[:, 1:, 3]
    cut = CFG["deadband"] * 1e-4
    s = (new > old * np.exp(cut)).astype("i1") - (new < old * np.exp(-cut))
    signs = np.where(s[:, :-1] * s[:, 1:] == -1, s[:, :-1], 0)
    return np.pad(signs, ((0, 0), (1, 1))), np.pad(
        (s[:, :-1] == 0) | (s[:, 1:] == 0), ((0, 0), (1, 1))
    )


def stats(x, y):
    if (
        x.shape != y.shape
        or y.shape[1:] != (512, 4)
        or not np.isfinite(y).all()
        or y.min() <= 0
        or (y[:, :, 1] + 1e-8 < y[:, :, [0, 3]].max(2)).any()
        or (y[:, :, 2] - 1e-8 > y[:, :, [0, 3]].min(2)).any()
    ):
        raise ValueError("Invalid quotes")
    np.testing.assert_allclose(x[:, 0, 0], y[:, 0, 0], rtol=1e-8, atol=1e-8)
    a, quiet = turn(x)
    b, _ = turn(y)
    rel = 1e4 * np.abs(y - x) / x
    joint = rel.max(2) <= CFG["hit_bp"]
    eligible = np.ones_like(quiet)
    eligible[:, [0, -1]] = False

    def wicks(p):
        o, h, low, c = p.transpose(2, 0, 1)
        return (
            np.stack(((h - np.maximum(o, c)) / o, (np.minimum(o, c) - low) / o), -1)
            * 1e4
        )

    wickerr = abs(wicks(y) - wicks(x))
    e = np.log(y[:, :, 3] / x[:, :, 3]) * 1e4
    summary = {}
    per = {}
    for label, (lo, hi) in BANDS.items():
        s = slice(511 - hi, 512 - lo)
        price = rel[:, s].mean(1)
        truth = a[:, s] != 0
        called = b[:, s] != 0
        hits = truth & (a[:, s] == b[:, s])
        q = quiet[:, s]
        trend = eligible[:, s] & ~truth & ~q

        def rate(ok, total):
            return float((ok & total).sum() / total.sum()) if total.any() else None

        item = dict(
            ohlc=price.mean(0).tolist(),
            mae=float(price.mean()),
            four=float(joint[:, s].mean()),
            wicks=wickerr[:, s].mean((0, 1)).tolist(),
            joint=rate(hits & joint[:, s], truth),
            quiet=rate(called, q),
            trend=rate(called, trend),
            peak=int((a[:, s] == 1).sum()),
            valley=int((a[:, s] == -1).sum()),
        )
        for k, d in (("peak", 1), ("valley", -1)):
            item[k + "_recall"] = rate(hits, a[:, s] == d)
            item[k + "_precision"] = rate(hits, b[:, s] == d)
        summary[label] = item
        per[label] = dict(
            mae=price.mean(1), correct=(hits & joint[:, s]).sum(1), turns=truth.sum(1)
        )
    endpoints = abs(e[:, [255, 511]])
    summary["anchors"] = dict(
        mae=float(endpoints.mean()), each=endpoints.mean(0).tolist()
    )
    summary["step_mae"] = float(abs(np.diff(e, axis=1)).mean())
    summary["block_bias_mae"] = float(abs(e.reshape(len(e), 16, 32).mean(-1)).mean())
    per["anchors"] = {"mae": endpoints.mean(1)}
    return summary, per


def contrasts(a, b, blocks):
    # Positive means lower error or more joint successes. Market periods remain paired.
    groups, ix = np.unique(blocks, return_inverse=True)
    n = len(groups)
    if n < CFG["minimum_blocks"]:
        return {"supported": False, "blocks": n}
    rnd = np.random.default_rng(CFG["block_seed"])
    draws = rnd.multinomial(n, [1 / n] * n, size=CFG["draws"])

    def ratio(num, den):
        u = np.bincount(ix, weights=num)
        v = np.bincount(ix, weights=den)
        base = draws @ v
        ok = base > 1e-10
        if ok.sum() < 2850 or v.sum() <= 1e-10:
            return None
        sample = (draws[ok] @ u) / base[ok]
        return dict(
            gain=float(u.sum() / v.sum()),
            lower=float(np.quantile(sample, 0.025 / 3)),
            upper=float(np.quantile(sample, 1 - 0.025 / 3)),
        )

    out = {"blocks": n, "supported": True}
    for k in (*BANDS, "anchors"):
        out[k] = ratio(b[k]["mae"] - a[k]["mae"], b[k]["mae"])
    for k in ("primary", "all"):
        out[k + "_joint"] = ratio(a[k]["correct"] - b[k]["correct"], b[k]["turns"])
    return out


def evaluate(data):
    blocks = data["blocks"]
    y = data["truth"]
    summary = {}
    per = {}
    for k in ROLES:
        value = np.broadcast_to(y[:, :1, :1], y.shape) if k == "flat" else data[k]
        summary[k], per[k] = stats(y, value)
    for k in ("locked", "repinned"):
        delta = (
            np.abs(np.log(data[k][:, [255, 511], 3] / data["old"][:, [255, 511], 3]))
            * 1e4
        )
        if delta.max() > 0.005:
            raise ValueError("Endpoint constraint failed")
    comparisons = {
        k: contrasts(per["free"], per[k], blocks) for k in ROLES if k != "free"
    }
    for k in ("price", "locked"):
        comparisons[k + "_vs_old"] = contrasts(per[k], per["old"], blocks)
    return dict(
        windows=len(y),
        market_blocks=len(np.unique(blocks)),
        metrics=summary,
        vs=comparisons,
    )


def decide(results):
    def assess(report):
        m = report["metrics"]
        comp = report["vs"]
        if not all(c["supported"] for c in comp.values()):
            return dict(supported=False)

        def gain(ref, key, bound):
            v = comp[ref][key]
            return bool(v and v["gain"] >= bound and v["lower"] > 0)

        def no_harm(ref, band):
            a, b = m["free"][band], m[ref][band]
            return all(
                (a[k] or 0) >= (b[k] or 0) - CFG["turn_margin"]
                for k in (
                    "peak_recall",
                    "valley_recall",
                    "peak_precision",
                    "valley_precision",
                )
            )

        target = m["free"]["primary"]
        scope = ("all", "primary")
        if (
            min(target["peak"], target["valley"]) < 64
            or target["quiet"] is None
            or target["trend"] is None
            or any(comp["old"][k + "_joint"] is None for k in scope)
        ):
            return dict(supported=False)
        old = all(gain("old", k, CFG["minimum_gain"]) for k in scope)
        safe = all(
            no_harm("old", k)
            and m["free"][k]["quiet"] is not None
            and m["free"][k]["quiet"] <= CFG["flat_cap"]
            and m["free"][k]["trend"] is not None
            and m["free"][k]["trend"] <= CFG["flat_cap"]
            for k in scope
        )
        tails = all(
            m["free"][k]["mae"] <= (1 + CFG["history_giveback"]) * m["old"][k]["mae"]
            for k in ("far", "recent", "last")
        )
        levels = max(target["ohlc"]) <= CFG["price_bp"]
        joint = all(gain("old", k + "_joint", 0.05) for k in scope)
        memory = all(
            gain("price", k, CFG["mechanism_gain"]) and no_harm("price", k)
            for k in scope
        )
        endpoint = all(
            gain(k, "anchors", CFG["minimum_gain"])
            and gain(k, "all", CFG["mechanism_gain"])
            for k in ("locked", "repinned")
        )
        return dict(
            supported=True,
            improves_price=old,
            turn_guard=safe,
            tail_guard=tails,
            level_guard=levels,
            joint_better=joint,
            extra_embedding_value=memory,
            endpoint_value=endpoint,
            useful_repair=old and safe and tails and joint and levels,
            beats_simple_price=all(
                gain(k, "primary", 0.05) for k in ("dct", "shuffle", "flat")
            ),
        )

    reports = [results[str(s)]["1"] for s in CFG["seeds"]]
    flags = [assess(v) for v in reports]
    both = all(f["supported"] for f in flags)
    common = (
        {k: all(f[k] for f in flags) for k in flags[0]}
        if both
        else {"supported": False}
    )
    return dict(
        stage="development_only",
        by_seed=dict(zip(map(str, CFG["seeds"]), flags)),
        both=common,
        conclusion="insufficient_support"
        if not both
        else "repair_supported"
        if common["useful_repair"]
        else "not_passed",
        protocol="No promotion, no automatic holdout or extra updates.",
    )
