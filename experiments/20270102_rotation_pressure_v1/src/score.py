"""Price restoration and the unrehearsed questions. FP32 saved prefixes only."""

import numpy as np
from base import ensure, digest
from calibration import bridge, raw_ids
from samples import fields, local, streams, block
from transport import (
    encode,
    restore,
    span,
    rotate_inputs,
    fixed,
    fixed_span,
    predict,
    ceiling,
    residual,
)
from windows import addresses


def sign(y):
    return np.sign(y) * (np.abs(y) > 1e-8)


def answers(y):
    return np.column_stack(
        (
            sign(sign(y).sum(1)),
            sign(y.max(1) + y.min(1)),
            sign(y[:, : y.shape[1] // 2].sum(1) - y[:, y.shape[1] // 2 + 1 :].sum(1)),
        )
    )


def turns(c):
    d = np.diff(c, axis=1)
    return (
        (np.sign(d[:, :-1]) != np.sign(d[:, 1:]))
        & (np.abs(d[:, :-1]) > 1e-8)
        & (np.abs(d[:, 1:]) > 1e-8)
    )


def precision(p, x, q, z):
    v = restore(z, q)
    err = np.abs(v - p).max(2)
    exact = float(np.max(np.abs(restore(encode(x, q, float), q) - p)))
    # Add only 1 log bp to one high, a third of the probes early, middle and late.
    pos = np.arange(len(x)) % 3
    probe = p.copy()
    probe[np.arange(len(x)), np.array([0, 255, 511])[pos], 1] += 1.0
    response = restore(encode(fields(probe), q), q) - v
    delta = np.abs(response - (probe - p)).max(2)
    data = turns(p[:, :, 3])
    read = turns(v[:, :, 3])
    return np.array(
        [
            len(x),
            err.size,
            err.max(),
            exact,
            (err > 0.5).sum(),
            (err.max(1) > 0.5).sum(),
            err.sum(),
            err[:, :128].sum(),
            err[:, -128:].sum(),
            data.sum(),
            (data & ~read).sum(),
            (read & ~data).sum(),
            delta.max(),
            (delta.max(1) > 0.5).sum(),
        ]
    )


def combined(parts):
    a = np.stack(parts)
    t = a.sum(0)
    t[[2, 3, 12]] = a[:, [2, 3, 12]].max(0)
    return dict(
        windows=int(t[0]),
        bars=int(t[1]),
        max_bp=t[2],
        max_fp64=t[3],
        failed=int(t[4]),
        failed_windows=int(t[5]),
        mae=t[6] / t[1],
        old=4 * t[7] / t[1],
        recent=4 * t[8] / t[1],
        turns=int(t[9]),
        misses=int(t[10]),
        extra=int(t[11]),
        single_error=t[12],
        single_failures=int(t[13]),
        passed=bool(
            t[2] <= 0.5 and t[3] < 1e-5 and t[10] == 0 and t[11] == 0 and t[12] <= 0.5
        ),
    )


def queries(p, x, m, n, qs, check):
    rows = m[:, 0]
    i = m[:, 1]
    picks = rows[:, None], i[:, None] - 1 + np.r_[0, n, raw_ids(n)]
    raw = p[picks[0], picks[1], 3].astype(np.float32).astype(float)
    raw = raw[:, 1:] - raw[:, :1]
    f = local(x, m, n)
    ensure((f[:, :, 1] == 0).all(), "nonzero local gap")
    panel = {"raw2": raw, "raw6": raw, "fixed": fixed_span(fixed(x), i, i + n, rows)}
    full = {}
    for key, q in qs.items():
        z = encode(x, q)
        panel[key] = span(z, i, i + n, q, rows)[:, [0, 2, 3]]
        precise = span(encode(x, q, float), i, i + n, q, rows)[:, [0, 2, 3]]
        ensure(
            np.allclose(precise, rotate_inputs(f, q), atol=1e-7, rtol=1e-9),
            "prefix mismatch",
        )
        if check:
            full[key] = precision(p, x, q, z)
    return panel, f, full


def stats(n, regions, readings, heads, qs, seed):
    d = regions[:, :, 0]
    c = d.cumsum(1)
    y = bridge(c)
    # Target 2 uses actual extremes over all OHLC, not close extremes of the bridge.
    o = c - d + regions[:, :, 1]
    m = 0.5 * (c + o + regions[:, :, 3])
    highs = m + regions[:, :, 2] * 0.5
    lows = m - regions[:, :, 2] * 0.5
    ref = answers(y)
    ref[:, 1] = sign(highs.max(1) + lows.min(1) - c[:, -1])
    values = {}
    outputs = {}
    err = {}
    for k, h in heads.items():
        est = predict(readings[k], h)
        err[k] = np.square(y - est).mean(1)
        out = answers(est)
        path = np.column_stack(
            [
                np.zeros(len(y)),
                est + readings[k][:, [0]] * np.arange(1, n) / n,
                readings[k][:, 0],
            ]
        )
        out[:, 1] = sign(path.max(1) + path.min(1) - readings[k][:, 0])
        outputs[k] = out
    # These two familiar questions never select writers or fit the price maps.
    groups = ["count", "extent", "timing"]
    for j, title in enumerate(groups):
        values[title + "_tie"] = 1.0 * (ref[:, j] == 0)
        for name in outputs:
            v = 0.5 * outputs[name][:, j] * ref[:, j]
            values[title + "_" + name] = v
            if name in ["time", "zero", "fixed", "raw2", "raw6", "opposite"]:
                values[title + "_vs_" + name] = (
                    0.5 * outputs["both"][:, j] * ref[:, j] - v
                )
    for k in readings:
        if k not in ("raw2", "raw6"):
            ensure(
                np.array_equal(readings[k][:, 0], readings["time"][:, 0]),
                "different endpoint",
            )
    base = residual(y, readings["time"])
    total = np.mean(base * base)
    for name in err:
        values["mse_" + name] = err[name]
        if name != "both":
            values["gain_" + name] = err[name] - err["both"]
    values["bare_gain"] = err["original_time"] - err["original"]
    # Point by point reflection about the previous close, preserving range.
    rng = np.random.default_rng(seed)
    null = np.zeros(len(y))
    for repeat in range(4):
        s = 2 * rng.integers(2, size=d.shape) - 1
        alt = regions * s[:, :, None]
        alt[:, :, 2] = regions[:, :, 2]
        z = bridge(alt[:, :, 0].cumsum(1))
        for k, coef in [("both", -1), ("time", 1)]:
            pred = predict(rotate_inputs(alt, qs[k]), heads[k])
            null += coef * np.square(z - pred).mean(1) / 4
    # Use exact local features for both natural and reflected sides of this comparison.
    gap = np.zeros(len(y))
    for k, coef in [("both", -1), ("time", 1)]:
        pred = predict(rotate_inputs(regions, qs[k]), heads[k])
        gap += coef * np.square(y - pred).mean(1)
    values["natural_exact"] = gap
    values["null"] = null
    values["excess"] = gap - null
    return values, dict(
        raw_ceiling=ceiling(y, readings["raw2"]),
        raw_energy=float(np.square(residual(y, readings["raw2"])).mean()),
        ceiling=ceiling(y, readings["time"]),
        energy=float(total),
        explained={k: float(1 - v.mean() / total) for k, v in err.items()},
    )


def audit(rows, n, qs, heads, early, seed):
    ix, prods = addresses(rows, n)
    ensure(max(m["last"] for m in early["data"].values()) + 1 < ix[:, 2].min(), "split")
    runs = [queries(p, x, m, n, qs, n == 64) for p, x, m in streams(rows, ix, n)]
    f = np.concatenate([u[1] for u in runs])
    reads = {k: np.concatenate([u[0][k] for u in runs]) for k in heads}
    price = {k: combined([u[2][k] for u in runs]) for k in runs[0][2]}
    values, info = stats(n, f, reads, heads, qs, seed)
    out = block(ix, values)
    raw = f[:, :, 2].sum(1)
    quiet = np.zeros(len(ix), dtype=bool)
    for j in np.unique(ix[:, 3]):
        pick = ix[:, 3] == j
        quiet[pick] = raw[pick] <= np.median(raw[pick])
    info["subsets"] = {
        name: dict(
            n=int(w.sum()),
            gain=float(values["gain_time"][w].mean()),
            extra=float(values["excess"][w].mean()),
        )
        for name, w in [("lower", quiet), ("upper", ~quiet)]
        if w.any()
    }

    def positive(keys):
        return all(out["stats"][k]["stable"] for k in keys)

    out.update(
        n=len(ix),
        mothers=len(np.unique(ix[:, 0])),
        products=prods,
        addresses=digest(ix.tolist()),
        info=info,
        price=price,
        weak=positive(["bare_gain"]),
        increment=positive(
            [
                "gain_time",
                "gain_zero",
                "gain_opposite",
                "gain_fixed",
                "gain_raw2",
                "excess",
            ]
        ),
        transfer=positive(
            [
                task + "_vs_" + ctrl
                for task in ("count", "extent", "timing")
                for ctrl in ("time", "fixed", "raw2")
            ]
        ),
    )
    return out
