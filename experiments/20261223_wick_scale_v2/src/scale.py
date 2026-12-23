"""Training addresses only, no model or parameter search."""

from pathlib import Path
import hashlib, json, csv, sys
import numpy as np
from .market import ROOT, BOUND
from .market import extract


def measures(x):
    o, h, l, c = np.moveaxis(x, -1, 0)
    w = np.stack((h - np.maximum(o, c), np.minimum(o, c) - l), -1)
    assert w.min() >= 0 and np.isfinite(w).all()
    return w


def report(w):
    a = w.reshape(-1)
    n = int(np.ceil(len(a) * 0.01))
    top = np.partition(a, -n)[-n:]
    return dict(
        bars=int(a.size // 2),
        upper_zero=float((w[..., 0] == 0).mean()),
        lower_zero=float((w[..., 1] == 0).mean()),
        both_zero=float((w == 0).all(-1).mean()),
        no_wicks_pass=float((w < 0.5).all(-1).mean()),
        rms=float(np.mean(a * a) ** 0.5),
        top1_square=float((top**2).sum() / max(1e-30, a @ a)),
        top1_abs=float(top.sum() / max(1e-30, a.sum())),
        quantiles=np.quantile(a, [0.5, 0.9, 0.99, 0.999]).tolist(),
    )


def canonical(r):
    # Use explicit delivery fields, never decode a short instrument suffix.
    try:
        y = float(r["delivery_year"])
        m = float(r["delivery_month"])
    except (ValueError, TypeError, KeyError):
        return None
    if not (1900 <= y <= 2099 and y.is_integer() and 1 <= m <= 12 and m.is_integer()):
        return None
    ex, pr = r["exchange_id"], r["product_id"]
    if not ex or not pr or not r["instrument_id"].startswith(ex + "." + pr):
        return None
    return f"{ex}.{pr}{int(y):04d}{int(m):02d}"


def ticks(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == BOUND["metadata_sha"]
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = {}
        for r in csv.DictReader(fh):
            if r["ins_class"] != "FUTURE":
                continue
            k = canonical(r)
            if k is None:
                continue
            rows.setdefault(k, []).append(r)
    info = {}
    for k, data in rows.items():
        if len(data) != 1:
            continue
        r = data[0]
        if not r["price_tick"]:
            continue
        v = float(r["price_tick"])
        if v > 0 and np.isfinite(v):
            info[k] = v
    return info


def tick_summary(x, contracts, info):
    q = np.exp(x / 1e4)
    tick = np.array([info.get(k, np.nan) for k in contracts])
    grid = q / tick[:, None, None]
    matching = np.isfinite(tick) & (np.abs(grid - np.rint(grid)).max((1, 2)) < 1e-6)
    sel = q[matching]
    if not len(sel):
        return dict(eligible=0, excluded=len(q), unknown=int(np.isnan(tick).sum()))
    shift = 1e4 * np.log1p(tick[matching, None] / sel[..., 1])
    return dict(
        eligible=int(matching.sum()),
        excluded=int((~matching).sum()),
        unknown=int(np.isnan(tick).sum()),
        one_tick_below_half=float((shift < 0.5).mean()),
        bp_quantiles=np.quantile(shift, [0, 0.1, 0.5, 0.9, 1]).tolist(),
    )


def main(folder):
    rows, t, prices = extract(folder)
    x = prices[:, 1, -512:]
    times = t[:, 1, -512:]
    assert len(x) == BOUND["train_fn"]["pairs"] and times.max() < np.datetime64(
        "2022-10-01", "m"
    ).astype("i8")
    assert (np.diff(times, axis=1) > 0).all()
    sym = np.array([r[0] for r in rows])
    contracts = [r[1] for r in rows]
    blocks = np.array([r[2] for r in rows])
    for p in np.unique(sym):
        y = times[sym == p]
        z = y[y[:, 0].argsort()]
        assert (z[:-1, -1] < z[1:, 0]).all()
    w = measures(x)
    small = w[:, -16:]
    by_product = {p: report(w[sym == p]) for p in np.unique(sym)}
    by_block = {str(b): report(w[blocks == b]) for b in np.unique(blocks)}
    info = ticks(Path(BOUND["metadata"]))
    r = dict(
        training_only=True,
        windows=len(x),
        products=len(by_product),
        blocks=len(by_block),
        full=report(w),
        end16=report(small),
        ticks=tick_summary(x, contracts, info),
        product=by_product,
        block=by_block,
    )
    out = ROOT / "reports/20261223_cpu"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scale.json").open("x") as f:
        json.dump(r, f, allow_nan=False, indent=2)
        f.write("\n")
    print({k: v for k, v in r.items() if k not in ("product", "block")})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
