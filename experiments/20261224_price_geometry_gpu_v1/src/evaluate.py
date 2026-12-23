"""Development only at the locked endpoint, no gradients or model selection."""

import numpy as np
import torch
from .identity import CFG, save
from .inference import panel, Precision, batch, initial, diagnostic_batch, diagnostics
from .metrics import measure
from .price import core, cold, follow
from .train import ARMS
from .readout import (
    Ridge,
    controls,
    labels,
    summary,
    correct,
    train_pca,
    lower_bounds,
    stratified,
    four,
)


def features(net, zero, q, precision, pca):
    out = panel(net, q, precision, True)
    x = {a: out[a] for a in (*ARMS, "linearized")}
    x["initial"] = initial(zero, q, False)
    if pca is not None:
        x.update(controls(q, pca))
    return out, x


def calibration(net, zero, data, pca, precision):
    q, _ = data.arrays(data.full["calibration", 1])
    cells, _ = labels(q)
    _, x = features(net, zero, q, precision, pca)
    return {k: Ridge(v, cells, k in ARMS) for k, v in x.items()}


def score(probes, x, extra):
    return {
        key if method == "linear" else key + "_" + method: s
        for key, v in x.items()
        for method, s in probes[key].score(v, extra).items()
    }


def extreme(p):
    h = p[:, :256, 1].argmax(1)
    low = p[:, :256, 2].argmin(1)
    return np.sign(low - h), h, low


def run_full(net, zero, data, probes, pca, k, precision, folder):
    rows = data.full["development", k]
    q, t = data.arrays(rows)
    cells, unique = labels(q)
    truth, u, v = extreme(q)
    assert np.array_equal(truth == 0, cells == -1)
    aux = []
    predictions = []
    recovered = []
    details = []
    for s in batch(len(rows), 256):
        out, x = features(net, zero, q[s], precision, pca)
        predictions.append(score(probes, x, k == 1))
        aux.append(
            diagnostic_batch(net, q[s], out, data.scale[CFG["periods"].index(k)])
        )
        recovered.append(out["model"])
        details.append(out["base"])
    p = np.concatenate(recovered)
    ix = np.linspace(0, len(q) - 1, min(12, len(q)), dtype=int)
    np.savez_compressed(
        folder / f"examples-{k}.npz",
        rows=np.asarray(rows, dtype=str)[ix],
        index=ix,
        truth=q[ix],
        price=p[ix],
        tick=t[ix],
    )
    base = np.concatenate(details)
    s1, h, low = extreme(p)
    scores = {a: np.concatenate([r[a] for r in predictions]) for a in predictions[0]}
    scores.update(
        decoded=s1, direction_only=np.where(q[:, 255, 3] < q[:, 0, 0], 1.0, -1.0)
    )
    hits = {a: correct(y, cells) for a, y in scores.items()}
    blocks = np.asarray([r[3] for r in rows])
    bounds = lower_bounds(hits, cells, blocks) if k == 1 else None
    price, per, ok = measure(q, p, np.full(len(q), 512), t, True)
    ref, _, _ = measure(q, base, np.full(len(q), 512), t, True)
    for a, r in ((price, p), (ref, base)):
        a["all_windows"] = float((np.abs(np.log(r / q)) * 1e4 < 0.5).all((1, 2)).mean())
        a["raw_mae_by_product"] = {}
        products = np.array([row[0] for row in rows])
        for prod in np.unique(products):
            sel = products == prod
            err = np.abs(r[sel] - q[sel])
            a["raw_mae_by_product"][str(prod)] = dict(
                mae=err.mean((0, 1)).tolist(),
                p95=np.quantile(err, 0.95, axis=(0, 1)).tolist(),
            )
    keep = cells >= 0
    summary_rows = {key: summary(hits[key], cells) for key in hits}
    exact = (u == h) & (v == low)
    np.savez_compressed(
        folder / f"order-{k}.npz",
        rows=np.array(rows, dtype=str),
        cells=cells,
        unique=unique,
        truth_high=u,
        truth_low=v,
        decoded_high=h,
        decoded_low=low,
        per_window=per,
        per_bar=ok,
        **scores,
    )
    strata = stratified(q, cells, hits, rows, unique)
    return dict(
        n=len(q),
        main=k == 1,
        trained_question_diagnostic=diagnostics(np.sum(aux, axis=0)),
        price=price,
        base=ref,
        order=summary_rows,
        lower_bounds=bounds,
        decoded_positions=float(exact[keep].mean()),
        strata=strata,
    )


def context(net, zero, data, probes, precision, folder):
    rows = data.full["development", 1]
    q, t = data.arrays(rows)
    good = np.flatnonzero((t > 0) & (q[:, :256, 2].min(1) > 2 * t))
    if not len(good):
        return dict(passed=False, n=0)
    predictions = []
    pos = []
    for s in batch(len(good), 32):
        ii = good[s]
        alt = four(q[ii], t[ii])
        truth, u, v = extreme(alt)
        assert np.array_equal(
            truth.reshape(-1, 4), np.tile([1, -1, -1, 1], (len(ii), 1))
        )
        out, x = features(net, zero, alt, precision, None)
        scores = score(probes, x, False)
        _, h, low = extreme(out["model"])
        predictions.append(scores)
        pos.append(((u == h) & (v == low)).reshape(-1, 4))
    stored = {
        a: np.concatenate([r[a] for r in predictions]).reshape(-1, 4)
        for a in predictions[0]
    }
    correct4 = {a: y * np.asarray([1, -1, -1, 1]) > 0 for a, y in stored.items()}
    complete = {a: yes.all(1) for a, yes in correct4.items()}
    actual = np.concatenate(pos)
    np.savez_compressed(folder / "context.npz", index=good, both=actual, **stored)
    bounds = lower_bounds(
        complete,
        np.zeros(len(good), dtype="i8"),
        np.array([rows[j][3] for j in good]),
        1,
    )
    gates = dict(
        group=bool(complete["learned"].mean() >= 0.2),
        single=bool(correct4["learned"].mean() >= 0.7),
        gain=bool(complete["learned"].mean() - complete["initial"].mean() >= 0.05),
        decode=bool(actual.all(1).mean() >= 0.9),
        paired=bounds is not None
        and all(bounds[a][0] > 0 for a in ("direct", "fixed")),
    )
    return dict(
        gates=gates,
        passed=all(gates.values()),
        n=len(good),
        excluded=len(q) - len(good),
        bounds=bounds,
        both=float(actual.all(1).mean()),
        arms={
            a: dict(single=float(y.mean()), complete=float(complete[a].mean()))
            for a, y in correct4.items()
        },
    )


def decision(old, full, precision, counter):
    bounds = full["lower_bounds"]
    order = bounds is not None and all(
        bounds[k][0] > (0.02 if k in ("direct", "fixed") else 0.0)
        for k in ["direct", "fixed", "initial", "raw", "tail", "linearized"]
    )
    p = full["price"]
    history = (
        p["joint"] >= 0.5
        and p["far"] >= 0.4
        and old["decisions"]["model"]["all_views_and_wick"]
    )
    retained = (
        precision["passed"]
        and not old["lost"]
        and all(
            not (full["base"][k] >= v > p[k]) for k, v in [("joint", 0.5), ("far", 0.4)]
        )
    )
    gates = dict(
        history=history, protected=retained, new_order=order, context=counter["passed"]
    )
    return dict(
        checks=gates, all_pass=all(gates.values()), promotion=False, holdout=False
    )


@torch.no_grad()
def evaluate(net, zero, data, folder):
    net.eval()
    zero.eval()
    precision = Precision()
    old = core(net, zero, data, precision, folder)
    save(folder / "price.json", old)
    pca = train_pca(data)
    probes = calibration(net, zero, data, pca, precision)
    full = {}
    for k in CFG["periods"]:
        print("Full windows and cold starts", k, flush=True)
        full[k] = run_full(net, zero, data, probes, pca, k, precision, folder)
        full[k]["cold"] = cold(net, data, k, precision)
        save(folder / f"full-{k}.json", full[k])
    print("Matched four-way context and rolling single-wick trace", flush=True)
    counter = context(net, zero, data, probes, precision, folder)
    trace = follow(net, data, precision, folder)
    obs = precision.result()
    result = dict(
        decision=decision(old, full[1], obs, counter),
        precision=obs,
        context=counter,
        trace=trace,
    )
    save(folder / "verdict.json", result)
    return result
