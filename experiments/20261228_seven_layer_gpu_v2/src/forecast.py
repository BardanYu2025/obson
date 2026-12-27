"""Fixed calibration library. No development label, eligibility mask or address is a feature."""

import numpy as np
from . import blind
from .identity import CFG
from .horizon import SPEC, H, purged, targets
from .standalone import unit
from .trials import archive

BASES = ("content", "initial", "raw", "close", "recent")
SOURCES = BASES + tuple(k + "_scale" for k in BASES) + ("scale",)
METHODS = ("ridge", "cosine")
ROUTES = tuple(
    f"{m}_{k}" for m in METHODS for k in (*SOURCES, "shuffle", "shuffle_scale")
)
BATCH = 256


def observed(q, z, zero):
    """Inputs end at t. Replicate the model's historical scale in log bp."""
    if q.shape != (len(z), 512, 4) or z.shape != zero.shape or z.shape[1] != 4093:
        raise ValueError("only the learned 4093 coordinates")
    x = 1e4 * np.log(q / q[:, :1, :1])
    s = (
        (x[:, :, 1] - x[:, :, 2]).sum(1) + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    ) / 512
    s = np.where(s == 0, 1.0, s).astype("f4").astype("f8")
    x /= s[:, None, None]
    close = x[:, :, 3]
    prev = np.diff(close[:, -16:], axis=1)
    recent = np.column_stack(
        [close[:, -1] - close[:, -1 - h] for h in H]
        + [np.linalg.norm(prev[:, -h:], axis=1) for h in (5, 15)]
        + [close[:, -1], x[:, :, 1].max(1) - x[:, :, 2].min(1)]
    )
    out = dict(
        content=z,
        initial=zero,
        raw=x.reshape(len(q), -1),
        close=close,
        recent=recent,
        scale=np.log(s[:, None]),
    )
    if not all(np.isfinite(a).all() for a in out.values()):
        raise ValueError("invalid past features")
    return out


def simplex(a):
    """Euclidean projection of affine Brier predictions onto the probability simplex."""
    b = -np.sort(-a, axis=1)
    offset = np.max((b.cumsum(1) - 1) / np.arange(1, 4), axis=1)
    p = np.maximum(a - offset[:, None], 0.0)
    if not np.allclose(p.sum(1), 1, rtol=0, atol=1e-9):
        raise ArithmeticError("invalid probabilities")
    return p


def clean(scores):
    if not np.isfinite(scores).all() or scores.shape[1] != 5:
        raise ArithmeticError("forecast output")
    return np.column_stack(
        (simplex(scores[:, :3]), scores[:, 3], np.maximum(scores[:, 4], 0.0))
    )


def votes(sim, outcomes, k):
    """Top-k, sharing the last vote across all exact ties. No query batch statistics."""
    if not 1 <= k <= sim.shape[1] or sim.shape[1] != len(outcomes):
        raise ValueError("neighbor count")
    cut = np.partition(sim, -k, axis=1)[:, [-k]]
    above = sim > cut
    equal = sim == cut
    share = (k - above.sum(1)) / equal.sum(1)
    return (above + share[:, None] * equal) @ outcomes / k


def transform(x, s, key, meta):
    # Scalars come exclusively from this horizon's eligible calibration rows.
    scale = (s - meta["log_mean"]) / meta["log_sd"]
    if key == "scale":
        return scale, unit(np.column_stack((np.ones(len(s)), scale)))
    row = np.asarray(x, dtype=np.float64)
    if key.endswith("_scale"):
        return np.column_stack((row / meta["rms"], scale)), unit(
            np.column_stack((unit(row), np.ones(len(s)), scale))
        )
    return row, unit(row)


def paired_model(a, s, key, y, permutation):
    a = np.asarray(a, dtype=np.float64)
    rms = float(np.sqrt(a.var(0).sum()))
    meta = dict(
        log_mean=float(s.mean()),
        log_sd=float(s.std()) if np.ptp(s) > 0 else 1.0,
        rms=rms if rms > 1e-12 else 1.0,
    )
    x, bank = transform(a, s, key, meta)
    # Both real and shuffled calibrations have exactly the same design and penalty.
    target = (
        np.column_stack((y, y[permutation]))
        if key in ("content", "content_scale")
        else y
    )
    if np.all(x == x[:1]):
        w = np.zeros((x.shape[1] + 1, target.shape[1]))
        w[-1] = target.mean(0)
        df = dict(bounded_df=0.0, constant=True)
    else:
        _, w, df = blind.solutions(x, target, np.ones(len(x)))
    return w, bank, target, dict(**meta, **df, n=len(y), columns=x.shape[1])


def apply_model(x, s, key, fit, k):
    w, bank, y, meta = fit
    x, query = transform(x, s, key, meta)
    pred = blind.probe(x, w)
    similar = votes(query @ bank.T, y, k)
    outputs = {}
    for m, r in zip(METHODS, (pred, similar)):
        outputs[m + "_" + key] = clean(r[:, :5])
        if r.shape[1] > 5:
            outputs[m + "_" + key.replace("content", "shuffle")] = clean(r[:, 5:])
    return outputs


def forecasts(train, test, labels, h, subset=None):
    """Predict every query. Missing future targets affect the library only."""
    if not (np.isfinite(labels).all(1) | np.isnan(labels).all(1)).all():
        raise ValueError("partially invalid targets")
    valid = np.isfinite(labels).all(1)
    if subset is not None:
        valid = valid & subset
    y = labels[valid]
    k = SPEC["neighbors"]
    if len(y) < k:
        raise ValueError("library too small")
    perm = np.random.default_rng(SPEC["seed"] + h).permutation(len(y))
    n = len(test["scale"])
    out = {key: np.full((n, 5), np.nan) for key in ROUTES}
    params = {}
    diagnostics = {}
    for key in SOURCES:
        src = key.removesuffix("_scale")
        model = paired_model(train[src][valid], train["scale"][valid], key, y, perm)
        w, _, _, meta = model
        params[key] = w
        diagnostics[key] = meta
        for start in range(0, n, BATCH):
            sl = slice(start, min(n, start + BATCH))
            scores = apply_model(test[src][sl], test["scale"][sl], key, model, k)
            for name, v in scores.items():
                out[name][sl] = v
    out["constant"] = np.tile(y.mean(0), (n, 1))
    out["naive"] = out["constant"].copy()
    out["naive"][:, 3] = 0.0
    out["naive"][:, 4] = np.abs(test["recent"][:, {1: 0, 5: 3, 15: 4}[h]]) * np.exp(
        test["scale"][:, 0]
    )
    if not all(
        np.isfinite(v).all() and np.allclose(v[:, :3].sum(1), 1) for v in out.values()
    ):
        raise ValueError("prediction coverage")
    return out, params, diagnostics


def errors(y, pred):
    return np.column_stack(
        (
            ((pred[:, :3] - y[:, :3]) ** 2).sum(1),
            np.abs(pred[:, 3] - y[:, 3]),
            np.abs(pred[:, 4] - y[:, 4]),
        )
    )


def diagnose(train, y, h, clock, params, meta):
    sub, val = purged(clock)
    valid = np.isfinite(y).all(1)
    use = val & valid
    if not use.any():
        raise ValueError("empty chronological validation")
    future = {k: v[use] for k, v in train.items()}
    forward, past_w, info = forecasts(train, future, y, h, sub)
    earlier = sub & valid
    past_errors = {}
    check = {}
    for key in SOURCES:
        src = key.removesuffix("_scale")
        x, _ = transform(train[src][valid], train["scale"][valid], key, meta[key])
        fitted = clean(blind.probe(x, params[key][:, :5]))
        check[key] = errors(y[valid], fitted).mean(0).tolist()
        x0, _ = transform(train[src][earlier], train["scale"][earlier], key, info[key])
        early_pred = clean(blind.probe(x0, past_w[key][:, :5]))
        past_errors[key] = errors(y[earlier], early_pred).mean(0).tolist()
    return dict(
        fit_errors=check,
        forward_fit_errors=past_errors,
        forward_train=int((sub & valid).sum()),
        forward_n=int(use.sum()),
        bounded_df=info["content"]["bounded_df"],
        forward_errors={
            k: errors(y[use], v).mean(0).tolist() for k, v in forward.items()
        },
    )


def run(panel, root, folder):
    # The original external fit archive also has historical probe weights and labels.
    # Extract only the two distinct embeddings, never read its other fields here.
    with np.load(root / "fit" / "external.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["forecast_ids"], [r[2] for r in panel.fit_rows])
        train = observed(panel.arrays(panel.fit_rows)[0], f["content"], f["initial"])
    rows = panel.rows["development"]
    ids = np.asarray([r[2] for r in rows])
    with np.load(root / "native" / "states.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], ids)
        test = observed(panel.arrays(rows)[0], f["content"], f["initial"])
    labels = targets(panel, "fit")
    diagnostics = {}
    for h in H:
        print("Frozen forecasts", h, "min, all", len(rows), "queries", flush=True)
        out, weights, params = forecasts(train, test, labels[h], h)
        diagnostics[str(h)] = dict(
            calibration=params,
            **diagnose(train, labels[h], h, panel.future["fit"], weights, params),
        )
        archive(folder / f"heads-{h}.npz", **weights)
        # Convert each forecast to an actual quote before any development outcome exists.
        current = panel.tape[ids + 511, 4] / 1e4
        recorded = {}
        for name, v in out.items():
            quote = current * np.exp(v[:, 3] / 1e4)
            if not np.isfinite(quote).all() or not (quote > 0).all():
                raise ArithmeticError("forecast price outside numeric range")
            recorded[name] = np.column_stack((v, quote))
        archive(folder / f"predictions-{h}.npz", ids=ids, **recorded)
    return dict(
        all_queries=len(rows),
        calibration_only=diagnostics,
        real_parent_updates=0,
        error_columns=["brier", "absolute_close_log_bp", "absolute_rv_log_bp"],
        stored_columns=[
            "down",
            "flat",
            "up",
            "return_log_bp",
            "rv_log_bp",
            "forecast_close",
        ],
        rv_horizon=15,
    )


def benchmark():
    """Simulate one full-width library, with unrelated random features and outcomes."""
    from time import monotonic

    rng = np.random.default_rng(SPEC["seed"])
    n = SPEC["expected"]["fit_1"][0]
    rows = SPEC["expected"]["development_1"][0]
    z = rng.normal(size=(n, 4093)).astype("f4")
    s = rng.normal(size=(n, 1))
    y = np.column_stack(
        (np.eye(3)[rng.integers(0, 3, n)], rng.normal(size=n), rng.random(n))
    )
    t = monotonic()
    model = paired_model(z, s, "content", y, rng.permutation(n))
    train_sec = monotonic() - t
    x = rng.normal(size=(BATCH, 4093)).astype("f4")
    val = rng.normal(size=(BATCH, 1))
    tick = monotonic()
    for _ in range(3):
        pred = apply_model(x, val, "content", model, SPEC["neighbors"])
    query_sec = (monotonic() - tick) / 3
    if not all(np.isfinite(v).all() for v in pred.values()):
        raise ArithmeticError("synthetic pilot")
    # Two fits per horizon (full and chronological), all features costed at full width.
    secs = (
        len(CFG["arms"])
        * len(H)
        * len(SOURCES)
        * (2 * train_sec + np.ceil((rows + n) / BATCH) * query_sec)
    )
    return dict(
        fit_seconds=train_sec,
        batch_seconds=query_sec,
        synthetic_df=model[-1]["bounded_df"],
        projected_minutes=float(secs / 60),
    )
