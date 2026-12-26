"""Full panels and paired gaps. Primary errors always use unrounded prices."""

import io

import numpy as np

from .design import scale
from .identity import CFG
from .inference import batch, read_batch
from .legacy import weights

FIELDS = [
    "mae_bp",
    "miss",
    "window_miss",
    "far_miss",
    "recent_miss",
    "relative_mae",
    "grid_miss",
]
PINS = np.array(CFG["targets"]) - 1


def turns(x, y):
    u, v = np.diff(x, axis=1), np.diff(y, axis=1)
    real = u[:, 1:] * u[:, :-1] < 0
    pred = v[:, 1:] * v[:, :-1] < 0
    same = u[:, 1:] * v[:, 1:] > 0
    flat = (u[:, 1:] == 0) | (u[:, :-1] == 0)
    return np.stack(
        [
            a.sum(1)
            for a in [real, real & pred & same, ~real, ~real & pred, flat, flat & pred]
        ],
        1,
    )


def ratio(num, den):
    return float(num / den) if den else None


def turn_summary(a):
    t, h, n, f, g, r = a.sum(0)
    return dict(
        true=int(t),
        negative=int(n),
        recall=ratio(h, t),
        false=ratio(f, n),
        flat_false=ratio(r, g),
        nonflat_false=ratio(f - r, n - g),
    )


def metrics(q, p, tick):
    err = 1e4 * np.log(p / q)
    if not np.isfinite(err).all():
        raise FloatingPointError("price")
    e = np.abs(err)
    bad = e.max(-1) >= 0.5
    s = scale(q)
    grid = (np.max(np.abs(p - q), axis=2) >= 0.5 * tick[:, None]).mean(1)
    grid[tick <= 0] = np.nan
    mae = e.mean((1, 2))
    values = np.column_stack(
        (
            mae,
            bad.mean(1),
            bad.any(1),
            bad[:, :256].mean(1),
            bad[:, -64:].mean(1),
            np.where(s > 0, mae / np.maximum(s, 1.0e-30), np.nan),
            grid,
        )
    )
    u = tick > 0
    raw = turns(q[:, :, 3], p[:, :, 3])
    grid_turn = np.zeros_like(raw)
    grid_turn[u] = turns(
        np.rint(q[u, :, 3] / tick[u, None]), np.rint(p[u, :, 3] / tick[u, None])
    )
    return values, raw, grid_turn, err


def mean(x):
    ok = np.isfinite(x)
    return float(x[ok].mean()) if ok.any() else None


def summary(rows, d, ids):
    selected = [rows[i] for i in ids]
    v = d["values"][ids]
    seen = d["ticks"][ids] > 0
    turn = d["turns"][ids]
    return dict(
        **weights(selected),
        **dict(zip(FIELDS, map(mean, v.T))),
        grid_n=int(seen.sum()),
        scale_median=float(np.median(d["scales"][ids])),
        raw=turn_summary(turn),
        raw_on_grid=turn_summary(turn[seen]),
        rounded=turn_summary(d["grid_turns"][ids][seen]),
        errors_by_slot=d["miss"][ids].sum(0).tolist(),
        pin_mae=np.abs(d["signed"][ids]).mean((0, 2)).tolist(),
    )


def panel(net, data, tag, k, matched, prior, folder):
    rows = data.full[tag, k]
    parts = []
    signed = np.zeros((512, 4))
    absolute = signed.copy()
    by_field = signed.copy()
    for s in batch(len(rows)):
        q, t = data.arrays(rows[s])
        p = read_batch(net, q)["model"]
        v, raw, grid, err = metrics(q, p, t)
        signed += err.sum(0)
        absolute += np.abs(err).sum(0)
        by_field += (np.abs(err) >= 0.5).sum(0)
        parts.append(
            (v, raw, grid, err[:, PINS], (np.abs(err) >= 0.5).any(2), t, scale(q))
        )
        if s.start % 4096 == 0:
            print("Price", tag, k, s.start, len(rows), flush=True)
    keys = ("values", "turns", "grid_turns", "signed", "miss", "ticks", "scales")
    d = {name: np.concatenate(a) for name, a in zip(keys, zip(*parts))}
    del parts
    d.update(
        ids=np.array([r[2] for r in rows]),
        blocks=np.array([r[3] for r in rows]),
        products=np.array([r[0] for r in rows]),
    )
    report = dict(
        all=summary(rows, d, np.arange(len(rows))),
        matched=summary(rows, d, matched),
        slot_bias=(signed / len(rows)).tolist(),
        slot_mae=(absolute / len(rows)).tolist(),
        field_miss=by_field.astype(int).tolist(),
    )
    if tag == "development":
        with np.load(io.BytesIO(prior), allow_pickle=False) as original:
            for key in ["ids", "blocks", "ticks"]:
                np.testing.assert_array_equal(d[key], original[key])
            delta = np.abs(d["values"][:, 0] - original["mae"][:, 0])
            flips = np.abs(d["values"][:, 1] - (1 - original["per"][:, 1]))
            report["replay"] = dict(
                max_window_mae_difference=float(delta.max()),
                different_counts=int((flips > 0).sum()),
                absolute_net_missed_bars=int(round(512 * flips.sum())),
            )
            if delta.max() > CFG["drift_bp"] or flips.mean() > 1e-5:
                raise ValueError("Original development replay outside tolerance")
    np.savez_compressed(folder / f"{tag}-{k}.npz", matched=matched, **d)
    return report, d


def gaps(tr, dv, pairs, fields=FIELDS, label="development_minus_train"):
    i, j = pairs.T
    diff = dv["values"][j] - tr["values"][i]
    ok = np.isfinite(diff)
    assert ok[:, : min(5, len(fields))].all()
    # Independently resample each date axis, keep original matched-pair links.
    _, a = np.unique(tr["blocks"][i], return_inverse=True)
    _, b = np.unique(dv["blocks"][j], return_inverse=True)
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    valid = ok.astype(float)
    clean = np.where(ok, diff, 0.0)
    result = []
    for _ in range(CFG["draws"] // 50):

        def count(x):
            n = x.max() + 1
            return rng.multinomial(n, np.full(n, 1 / n), size=50)[:, x]

        w = (count(a) * count(b)).astype(float)
        den = w @ valid
        result.append(
            np.divide(w @ clean, den, out=np.full_like(den, np.nan), where=den > 0)
        )
    dist = np.concatenate(result)
    out = {}
    for h, name in enumerate(fields):
        vals = dist[:, h]
        enough = np.isfinite(vals).all()
        out[name] = dict(
            **{label: mean(diff[:, h])},
            pairs=int(ok[:, h].sum()),
            interval95=np.quantile(vals, [0.025, 0.975]).tolist() if enough else None,
        )
    return out


def prices(net, data, k, design, prior, folder):
    a, b = design["pairs"].T
    left, tr = panel(net, data, "train", k, a, None, folder)
    right, dv = panel(net, data, "development", k, b, prior, folder)
    return dict(train=left, development=right, gaps=gaps(tr, dv, design["pairs"]))
