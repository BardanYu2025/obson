"""Terminal development only. Compare both starts independently within each seed."""

import numpy as np
from .identity import CFG, save, read, digest
from .price import core, follow, cold
from .metrics import measure, stratify, eligible
from .inference import panel
from .legacy import weights
from .readout import order


def native(net, zero, data, k, folder):
    rows = data.full["development", k]
    q, t = data.arrays(rows)
    out = panel(net, q)
    p = out["model"]
    m, per, _ = measure(q, p, out["state"][:, 0], t, True)
    m["strata"] = stratify(rows, per)
    m["support"] = weights(rows)
    m["ohlc_violations"] = float(
        (
            (p[:, :, 1] < np.maximum(p[:, :, 0], p[:, :, 3]))
            | (p[:, :, 2] > np.minimum(p[:, :, 0], p[:, :, 3]))
        ).mean()
    )
    e = np.abs(np.log(p / q)) * 1e4
    mae = np.stack([x.mean((1, 2)) for x in (e, e[:, :64], e[:, -64:])], 1)
    m["mae"] = mae.mean(0).tolist()
    np.savez(
        folder / f"native-{k}.npz",
        per=per,
        mae=mae,
        ids=np.array([r[2] for r in rows]),
        blocks=np.array([r[3] for r in rows]),
        ticks=t,
    )
    if k == 1:
        m["order"] = order(net, zero, data, q, out, folder)
    return m


def evaluate(net, zero, data, folder):
    folder.mkdir(exist_ok=True, parents=True)
    result = dict(
        core=core(net, zero, data, folder),
        trace=follow(net, data, folder),
        native={},
        cold={},
    )
    for k in CFG["periods"]:
        print("Terminal development", k, "min", flush=True)
        result["native"][str(k)] = native(net, zero, data, k, folder)
        result["cold"][str(k)] = cold(net, data, k)
    save(folder / "result.json", result)


def paired_error(a, b, blocks):
    # Estimand: pooled mean per OHLC field, resampling whole calendar blocks.
    t, idx = np.unique(blocks, return_inverse=True)
    r = np.random.default_rng(CFG["bootstrap_seed"]).integers(
        len(t), size=(CFG["draws"], len(t))
    )

    def sums(v):
        return np.bincount(idx, weights=v[:, 0])[r].sum(1)

    def gain(x, y):
        return (x - y) / np.maximum(x, 1e-15)

    g = gain(a.mean(0), b.mean(0))
    bounds = np.quantile(gain(sums(a), sums(b)), [0.025, 0.975])
    return dict(
        gain=g.tolist(),
        interval=bounds.tolist(),
        passes=bool(g[0] >= 0.1 and min(g[1:]) >= -0.05 and bounds[0] > 0),
    )


def lost(a, b):
    bad = []

    def check(name, x, y, tol=0.02, larger=True):
        if x is None:
            return
        if y is None or (x - y if larger else y - x) > tol + 1e-12:
            bad.append(name)

    def protect(k, u, v):
        for f in ["joint", "far", "half_tick"]:
            check(k + "/" + f, u[f], v[f])
        for f in ["all", "one_tick"]:
            check(
                k + "/" + f + "/recall",
                u["turns"][f]["recall"],
                v["turns"][f]["recall"],
            )
        for f in ["all", "flat"]:
            check(
                k + "/" + f + "/false",
                u["turns"][f]["false_or_missing"],
                v["turns"][f]["false_or_missing"],
                0.01,
                False,
            )

    protect("primary", a["native"]["1"], b["native"]["1"])
    u, v = a["core"], b["core"]
    for k, row in u["scores"].items():
        protect(k, row["model"], v["scores"][k]["model"])
        ga, gb = [z["decision"]["by_view"][k]["gates"] for z in (u, v)]
        bad.extend(k + "/" + f + "/gate" for f in ga if ga[f] and not gb[f])
    for k, row in u["interventions"].items():
        z = v["interventions"][k]
        for f in ["overall", "worst_rate"]:
            check(k + "/" + f, row[f], z[f])
        if row["worst_rate"] >= 0.5 > z["worst_rate"]:
            bad.append(k + "/gate")
    return bad


def compare(left, right):
    a, b = [read(p / "result.json") for p in (left, right)]
    for k in CFG["periods"]:
        with (
            np.load(left / f"native-{k}.npz") as u,
            np.load(right / f"native-{k}.npz") as v,
        ):
            for key in ("ids", "blocks", "ticks"):
                assert np.array_equal(u[key], v[key])
            if k == 1:
                main = paired_error(u["mae"], v["mae"], u["blocks"])
    for name, keys in [
        ("fixed", ["ids", "addr", "truth", "blocks"]),
        ("conditional", ["ids", "addr", "truth", "blocks"]),
        ("natural", ["blocks", "cells"]),
        ("core", ["truth", "rows", "ticks"]),
    ]:
        with (
            np.load(left / (name + ".npz")) as u,
            np.load(right / (name + ".npz")) as v,
        ):
            assert all(np.array_equal(u[key], v[key]) for key in keys)
    fail = lost(a, b)
    adequate = all(
        eligible(r["native"]["1"]["support"])
        and r["core"]["decision"]["wick_support"]
        and all(v["adequate"] for v in r["core"]["decision"]["by_view"].values())
        for r in (a, b)
    )
    return dict(
        primary=main,
        lost=fail,
        adequate=adequate,
        relative=bool(adequate and main["passes"] and not fail),
        absolute={
            arm: r["core"]["decision"]["all_views_and_wick"]
            for arm, r in zip(CFG["arms"], (a, b))
        },
        order={
            arm: r["native"]["1"]["order"]["conditional"]["passes"]
            for arm, r in zip(CFG["arms"], (a, b))
        },
    )


def exposure(history):
    return digest(
        [
            [v[k] for k in ("step", "lr", "address", "bars", "windows", "fields")]
            for v in history
        ]
    )
