"""Paired inference on real market blocks. Identical draws for all arms and seeds."""

import numpy as np
import torch

from .identity import CFG
from .probes import extract, inputs, mapped, measure_mask, transfer, wick_scores
from .ridge import apply
from .wicks import WICK_GROUPS


def draws(block):
    keys, inv = np.unique(block, return_inverse=True)
    n = len(keys)
    weights = np.random.default_rng(3367).multinomial(
        n, np.ones(n) / n, size=CFG["bootstrap"]
    )
    return inv, np.vstack([np.ones(n), weights])


def aggregate(ids, v, n):
    counts = np.bincount(ids, minlength=n)
    z = np.zeros((n, v.shape[1]), float)
    np.add.at(z, ids, v)
    return z / np.maximum(counts, 1)[:, None], counts > 0


def means(design, vals, ok):
    i, wt = design
    v = np.zeros((wt.shape[1], vals.shape[1]))
    np.add.at(v, i[ok], vals[ok])
    denom = wt @ np.bincount(i[ok], minlength=wt.shape[1])
    if denom.min() <= 0:
        raise ValueError("empty bootstrap cell")
    return (wt @ v) / denom[:, None]


def ci(x):
    return [float(x[0]), *np.quantile(x[1:], [0.005, 0.995]).tolist()]


def summarize(dist, lower_is_better=False):
    sign = -1 if lower_is_better else 1
    return dict(
        value={k: ci(v) for k, v in dist.items()},
        advantage={
            k: ci(sign * (dist["active"] - v)) for k, v in dist.items() if k != "active"
        },
    )


def cells(design, t, pred):
    # Four sign cells, each parent with any eligible views in that cell counts once.
    n = len(design[0])
    y = t[:, 4]
    joint = np.isin(y, [0, 3])
    hits = np.stack([v == joint for v in pred.values()], 1)
    parts = []
    for c in range(4):
        ix = y == c
        a, ok = aggregate(t[ix, 0], hits[ix], n)
        parts.append(means(design, a, ok))
    dist = np.mean(parts, 0)
    info = summarize(dict(zip(pred, dist.T)))
    info["by_cell"] = {k: [float(v[0, j]) for v in parts] for j, k in enumerate(pred)}
    return info


def decide(metrics):
    pure = ("none", "extreme", "fixed", "untrained", "random")
    mask = all(
        task["advantage"][k][1] > 0 for task in metrics["mask"].values() for k in pure
    )
    shift = all(
        task["advantage"][k][0] >= 0.03 and task["advantage"][k][1] > 0
        for task in metrics["transfer"].values()
        for k in pure
    )

    # Far groups lack primary coverage. Keep them as a separate safety diagnostic.
    def protected(tag):
        return all(
            arm["active"]["both"] >= 0.5
            and arm["active"]["both"] - arm["none"]["both"] >= 0.25
            and arm["active"]["stable"] >= 0.7
            and arm["active"]["false_flip"] <= 0.1
            for name, arm in metrics["wick"].items()
            if name.startswith(tag)
        )

    protect = protected("near")
    far = protected("far")
    content = all(
        task["advantage"][k][1] > 0
        for task in metrics["transfer"].values()
        for k in (
            "address",
            "replacement",
            "matched_random",
            "surroundings",
            "wrong_background",
            "center_only",
        )
    )
    content = content and all(
        task["advantage"][k][1] > 0
        for task in metrics["mask"].values()
        for k in ("replacement", "matched_random", "surroundings")
    )
    context = all(
        task["advantage"][k][1] > 0 and task["advantage"][k][0] >= 0.03
        for task in metrics["transfer"].values()
        for k in (
            "fixed_shared",
            "initial_shared",
            "fixed_extreme",
            "fixed_fixed",
            "initial_untrained",
        )
    )
    return dict(
        mask=mask,
        transfer=shift,
        content=content,
        global_evidence=context,
        wick_near_protected=protect,
        wick_far_diagnostic=far,
        mechanism_supported=all([mask, shift, content, context, protect]),
    )


@torch.no_grad()
def evaluate(m, panels, addresses):
    ca, de = panels["cal"], panels["dev"]
    d = draws(de.block)
    m.assert_frozen()
    s = addresses["dev_mask"]
    names, z = measure_mask(
        m, torch.tensor(de.q, device=m.device), torch.tensor(s, device=m.device)
    )
    raw = {"mask": z, "blocks": de.block}
    res = dict(mask={}, transfer={}, wick={}, location={}, mask_columns=names)
    for j, key in enumerate(("path", "shape")):
        a, valid = aggregate(s[:, 0], z[:, j, :], len(de))
        values = means(d, a, valid)
        cols = dict(zip(names, values.T))
        res[key + "_choice"] = {k: ci(cols.pop(k)) for k in ("abstain", "extreme_hit")}
        res["mask"][key] = summarize(cols, True)
    for side in [1, -1]:
        print("Frozen natural transfer", side, flush=True)
        fit_rows = addresses["cal" + str(side)]
        score_rows = addresses["dev" + str(side)]
        c = extract(m, ca, fit_rows[:, :3], side)
        b = extract(m, de, score_rows[:, :3], side)
        assert np.array_equal(c["extreme_index"], fit_rows[:, 3]) and np.array_equal(
            b["extreme_index"], score_rows[:, 3]
        )
        y = np.isin(fit_rows[:, 4], [0, 3]).astype(int)
        pred, coef = transfer(c, y, b)
        res["transfer"][str(side)] = cells(d, score_rows, pred)
        raw.update({f"score_{side}_{k}": v.astype("i1") for k, v in pred.items()})
        raw.update({f"fit_{side}_{k}": v for k, v in coef.items()})
        ix = np.unique(score_rows[:, 0], return_index=True)[1]
        sub = score_rows[ix]
        res.setdefault("paired_transfer", {})[str(side)] = {}
        for op in ("reverse", "terminal"):
            other = inputs(extract(m, de, sub, side, intervention=op))
            pair = {}
            for name in CFG["arms"]:
                stats = coef[name][:64].reshape(4, 32)
                label = np.isin(sub[:, 4], [0, 3])
                replay = apply(
                    mapped(*other[name], name, stats), coef[name][64:]
                ).argmax(1)
                pair[name] = float(
                    ((pred[name][ix] == label) & (replay != label)).mean()
                )
                raw[f"paired_{side}_{op}_{name}"] = replay.astype("i1")
            res["paired_transfer"][str(side)][op] = pair
        res["location"][str(side)] = {}
        for k, v in b.items():
            if k.endswith("_index"):
                raw[f"route_{side}_{k}"] = v.astype("i2")
                res["location"][str(side)][k] = dict(
                    hit=float((v == score_rows[:, 3]).mean()),
                    near=float(((v >= 0) & (abs(v - score_rows[:, 3]) <= 4)).mean()),
                    abstain=float((v < 0).mean()),
                )
    for name, far, down in WICK_GROUPS:
        print("Paired critical and stable wick", name, flush=True)
        side = -1 if down else 1
        fit_rows = addresses["cal_" + name]
        rows = addresses["dev_" + name]
        c = extract(m, ca, fit_rows, side, 511 if far else 32)
        b = extract(m, de, rows, side, 511 if far else 32)
        summ, items = wick_scores(c, fit_rows, b, rows)
        res["wick"][name] = summ
        raw.update({f"{name}_{k}": v for k, v in items.items()})
        raw[name + "_selected_index"] = b["active_index"]
    res["checks"] = decide(res)
    res.update(
        seed=m.seed, steps=m.step, parent=m.parent, hashes=m.hashes(), promotion=False
    )
    m.assert_frozen()
    return res, raw
