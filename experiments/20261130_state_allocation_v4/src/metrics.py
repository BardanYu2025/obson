"""Dense held-out history reads, fixed masked tests and per-endpoint evidence."""

from __future__ import annotations

import numpy as np
import torch

from .common import HORIZONS, DESCRIPTION_POOLS, atomic
from .objective import query_weights, readings
from .views import U, sample, spans_for_mask


def prices(values, anchor):
    close = anchor * np.exp(values[:, 0])
    op = close * np.exp(-values[:, 2])
    return np.stack(
        (
            op,
            np.maximum(op, close) * np.exp(values[:, 3]),
            np.minimum(op, close) * np.exp(-values[:, 4]),
            close,
        ),
        1,
    )


def average(x, w):
    ok = np.isfinite(x) & (w > 0)
    return float(np.average(x[ok], weights=w[ok])) if ok.any() else None


def physical_desc(y, stats):
    out = y.reshape(3, 6).copy()
    out[:, 4] = np.expm1(out[:, 4].clip(-32, 32))
    out[:, 5] = np.sinh(out[:, 5].clip(-32, 32)) * stats["desc_delta"]
    return out.ravel()


def direction(log_prices):
    travel = np.abs(np.diff(log_prices)).sum()
    net = log_prices[-1] - log_prices[0]
    if travel > 0 and 2 * net >= travel:
        return 1
    if travel > 0 and -2 * net >= travel:
        return -1
    return 0


def description_cases(corpus, split, n):
    """Each supported horizon uses the same ordered addresses for A and every A-prime."""
    for h, pool in enumerate(DESCRIPTION_POOLS):
        try:
            corpus.distribution(split, pool)
        except ValueError:
            continue
        for i in range(n):
            yield h, description_address(corpus, split, pool, i)


def description_address(corpus, split, pool, i):
    return corpus.draw(split, pool, np.random.default_rng([727, split, pool, i]))


def measured_error(error, support, weight):
    """Exclude missing truth only. A failed read on eligible truth invalidates its mean."""
    mask = support & (weight > 0)
    failed = int(np.count_nonzero(mask & ~np.isfinite(error)))
    return (None if failed else average(error, weight * mask)), failed


def history_evidence(s, post, prior, stats):
    w = query_weights(s)
    sd = stats["y_sd"][s.period]
    truth = s.target
    levels, failed = {}, {}
    for name, pred in (("deployed", post), ("before_correction", prior)):
        sq = ((pred - truth) / sd) ** 2
        failed[name] = [
            int(np.sum((w > 0) & np.isfinite(truth[:, k]) & ~np.isfinite(sq[:, k])))
            for k in (0, 1)
        ]
        levels[name] = [
            None if failed[name][k] else average(sq[:, k], w) for k in (0, 1)
        ]
    idx = np.flatnonzero(s.facts[:28, 4])
    perpendicular = {}
    missing_blocks = 0
    excluded_blocks = 0
    for g in idx:
        take = np.flatnonzero(s.block == g)
        p = int(s.period[take[0]])
        if not np.isfinite(truth[take, 0]).all():
            excluded_blocks += 1
            continue
        residual = (post[take, 0] - truth[take, 0]) / stats["y_sd"][p, 0]
        if not np.isfinite(residual).all():
            missing_blocks += 1
            continue
        value = float(np.sum((residual - U @ (U.T @ residual)) ** 2) / 14)
        if np.isfinite(value):
            perpendicular.setdefault(p, []).append(value)
        else:
            missing_blocks += 1
    err = np.abs(prices(post, s.anchor) - s.physical[:, :4])
    err[~np.isfinite(truth[:, 0])] = np.nan
    err[s.current, 3] = np.nan
    strata = {}
    for p in np.unique(s.period):
        for age, mask in (
            ("current", s.current),
            ("1_16", (s.age > 0) & (s.age <= 16)),
            ("17_64", (s.age > 16) & (s.age <= 64)),
            ("65_plus", s.age > 64),
        ):
            ix = np.flatnonzero((s.period == p) & mask & np.isfinite(truth).any(axis=1))
            if not len(ix):
                continue
            ww = np.ones(len(ix)) if age == "current" else w[ix]
            price_ok = np.isfinite(truth[ix, 0])
            tails = []
            for k in range(4):
                use = price_ok & ~(s.current[ix] & (k == 3))
                values = err[ix[use], k]
                tails.append(
                    float(np.quantile(values, 0.95))
                    if len(values) and np.isfinite(values).all()
                    else None
                )
            supported_ohlc = np.broadcast_to(price_ok[:, None], (len(ix), 4)).copy()
            supported_ohlc[:, 3] &= ~s.current[ix]
            fields = {}
            for name, errors, eligible in (
                ("ohlc", err[ix], supported_ohlc),
                (
                    "shape",
                    np.abs(post[ix, 2:5] - truth[ix, 2:5]),
                    np.isfinite(truth[ix, 2:5]),
                ),
                (
                    "quantity",
                    np.abs(np.expm1(post[ix, 5:8]) - np.expm1(truth[ix, 5:8])),
                    np.isfinite(truth[ix, 5:8]),
                ),
            ):
                results = [
                    measured_error(e, m, ww) for e, m in zip(errors.T, eligible.T)
                ]
                fields[name + "_mae"] = [v for v, _ in results]
                fields[name + "_failed"] = [n for _, n in results]
                fields[name + "_support"] = (
                    ((ww > 0)[:, None] & eligible).sum(0).tolist()
                )
            strata[f"{p}/{age}"] = {
                **fields,
                "count": len(ix),
                "price_supported": int(np.isfinite(truth[ix, 0]).sum()),
                "reachable": int(s.reachable[ix].sum()),
                "ohlc_p95": tails,
            }
    last65 = np.flatnonzero(s.period == 0)[-65:]
    classification = None
    if len(last65) == 65 and np.array_equal(s.previous[last65[1:]], last65[:-1]):
        true_path = truth[last65, 0]
        read_path = post[last65, 0]
        if np.isfinite(true_path).all():
            classification = {
                "truth": direction(np.log(s.physical[last65, 3])),
                "reconstructed": direction(read_path)
                if np.isfinite(read_path).all()
                else None,
            }
    # No learned parameters. Subsample visible anchored prices by public calendar phase.
    interpolated = np.full(len(w), np.nan)
    for p in np.unique(s.period):
        ix = np.flatnonzero(s.period == p)
        keep = ix[s.reachable[ix] & ((s.slot[ix] == 15) | s.current[ix])]
        ix = ix[np.isfinite(truth[ix, 0])]
        if len(keep):
            interpolated[ix] = np.interp(
                -s.age[ix], -s.age[keep], s.visible_close[keep]
            )
    baseline = {}
    for name, estimate in (
        ("zero", np.zeros(len(w))),
        ("calendar_subsample", interpolated),
    ):
        dif = np.full(len(w), np.nan)
        linked = s.previous >= 0
        dif[linked] = estimate[linked] - estimate[s.previous[linked]]
        baseline[name] = [
            average(((val - truth[:, f]) / sd[:, f]) ** 2, w)
            for f, val in enumerate((estimate, dif))
        ]
    scope = {}
    for name, mask in (("anchored", s.reachable), ("unproven", ~s.reachable)):
        eligible = mask & np.isfinite(truth[:, 0]) & (w > 0)
        scope[name] = {
            "past_queries": int(eligible.sum()),
            "close_bp_mae": measured_error(
                np.abs(post[:, 0] - truth[:, 0]) * 1e4, eligible, w
            )[0],
        }
    return {
        "hour_landmarks": int(s.facts[28:, 4].sum()),
        "R_terms": levels,
        "analytic_price_controls": baseline,
        "price_connection": scope,
        "direction64": classification,
        "R_perp": float(np.mean([np.mean(v) for v in perpendicular.values()]))
        if perpendicular and not missing_blocks
        else None,
        "valid_blocks": len(idx) - excluded_blocks,
        "blocks_outside_price_support": excluded_blocks,
        "failed_blocks": missing_blocks,
        "failed_price_queries": failed,
        "strata": strata,
    }


def save_history_queries(path, s, post, prior):
    # Development output only. Preserve individual queries for pooled tail and coverage audits.
    with atomic(path) as tmp, tmp.open("wb") as f:
        np.savez_compressed(
            f,
            period=s.period,
            age=s.age,
            current=s.current,
            reachable=s.reachable,
            block=s.block,
            slot=s.slot,
            geom=s.geom,
            weight=query_weights(s),
            anchor=s.anchor,
            physical=s.physical,
            truth=s.target,
            deployed=post,
            before_correction=prior,
        )


@torch.no_grad()
def evaluate_endpoint(
    model, corpus, stats, sid, row, task, rng, horizon_index=2, query_path=None
):
    shard = corpus.shard(sid)
    hidden = spans_for_mask(shard, row, rng) if task == 1 else ()
    s = sample(shard, row, stats, hidden)
    z = model.encode(s)
    if task == 2:
        prediction = (
            model.describe(model.condition(z))[0].double().cpu().numpy() * stats["d_sd"]
            + stats["d_mu"]
        )
        truth = s.desc
        cols = slice(6 * horizon_index, 6 * horizon_index + 6)
        if not np.isfinite(truth[cols]).all():
            raise ValueError("Missing description truth for requested horizon")
        sq = (((prediction - truth) / stats["d_sd"]) ** 2)[cols]
        physical = np.abs(
            physical_desc(prediction, stats) - physical_desc(truth, stats)
        )[cols]
        return {
            "horizon_minutes": HORIZONS[horizon_index],
            "A_standardized_sq": [float(v) if np.isfinite(v) else None for v in sq],
            "A_failed_fields": int(np.sum(~np.isfinite(sq))),
            "A_physical_abs": [
                float(v) if np.isfinite(v) and np.isfinite(p) else None
                for v, p in zip(physical, prediction[cols])
            ],
        }
    if task == 0:
        ids = np.arange(len(s.current))
        post, prior, _ = readings(model, z, s, ids)
        post, prior = post.cpu().numpy(), prior.cpu().numpy()
        if query_path is not None:
            save_history_queries(query_path, s, post, prior)
        return history_evidence(s, post, prior, stats)
    ids = np.flatnonzero(s.hidden)
    post, _, _ = readings(model, z, s, ids)
    err = abs(post.cpu().numpy() - s.target[ids])
    known = (s.period == 0) & s.reachable & ~s.hidden & (s.x[:, 10] > 0)
    ref = None
    if known.any():
        ix = np.flatnonzero(known)
        interpolated = np.interp(-s.age[ids], -s.age[ix], s.visible_close[ix])
        ref = average(abs(interpolated - s.target[ids, 0]), np.ones(len(ids)))
    measured = [
        measured_error(err[:, k], np.isfinite(s.target[ids, k]), np.ones(len(ids)))
        for k in range(9)
    ]
    return {
        "hidden": list(map(int, hidden)),
        "absolute": [v for v, _ in measured],
        "field_failures": [k for _, k in measured],
        "interpolation_close_mae": ref,
    }


def paired_evaluation(model, corpus, stats, split, n, emit, query_dir=None):
    model.eval()
    sums = {k: [] for k in ("Rpath", "Radj", "Rperp", "A_trained_mse")}
    unavailable = []
    price_failures = np.zeros(2, dtype=int)
    failed_blocks = 0
    try:
        design = [(0, 0, 0), (1, 1, 0)] + [
            (2, p, h) for h, p in enumerate(DESCRIPTION_POOLS)
        ]
        horizon_scores = [[] for _ in HORIZONS]
        description_failures = np.zeros(3, dtype=int)
        for task, pool, h in design:
            try:
                corpus.distribution(split, pool)
            except ValueError:
                unavailable.append(
                    {
                        "task": task,
                        "horizon_minutes": HORIZONS[h] if task == 2 else None,
                    }
                )
                continue
            for i in range(n):
                rng = np.random.default_rng([727, split, pool, i])
                sid, row = (
                    description_address(corpus, split, pool, i)
                    if task == 2
                    else corpus.draw(split, pool, rng)
                )
                kwargs = {}
                if task == 0 and query_dir is not None:
                    kwargs["query_path"] = query_dir / f"{i:04d}-{sid}-{row}.npz"
                result = evaluate_endpoint(
                    model, corpus, stats, sid, row, task, rng, h, **kwargs
                )
                minute = int(corpus.shard(sid).time[row])
                trade_day = int(corpus.shard(sid).trade_day[row])
                emit(
                    {
                        "split": split,
                        "task": task,
                        "source": sid,
                        "row": row,
                        "minute_start_shanghai": minute,
                        "exchange_trade_day": str(np.datetime64(trade_day, "D")),
                        "market_week": (trade_day + 3) // 7,
                        **result,
                    }
                )
                if task == 0:
                    failed_blocks += result["failed_blocks"]
                    price_failures += result["failed_price_queries"]["deployed"]
                    for k, x in zip(
                        ("Rpath", "Radj", "Rperp"),
                        [*result["R_terms"]["deployed"], result["R_perp"]],
                    ):
                        if x is not None:
                            sums[k].append(x)
                if task == 2:
                    fields = result["A_standardized_sq"]
                    description_failures[h] += fields.count(None)
                    if None not in fields:
                        value = float(np.mean(fields))
                        horizon_scores[h].append(value)
                        sums["A_trained_mse"].append(value)
    finally:
        model.train()
    out = {k: float(np.mean(v)) if v else None for k, v in sums.items()}
    out["A_by_minutes"] = {
        str(h): {
            "n": len(v),
            "failed_fields": int(failed),
            "mse": float(np.mean(v)) if v and not failed else None,
        }
        for h, v, failed in zip(HORIZONS, horizon_scores, description_failures)
    }
    out["A_trained_mse"] = (
        float(np.mean([np.mean(v) for v in horizon_scores]))
        if all(horizon_scores) and not description_failures.any()
        else None
    )
    for i, key in enumerate(("Rpath", "Radj")):
        if price_failures[i]:
            out[key] = None
    out["failed_blocks"] = failed_blocks
    if failed_blocks:
        out["Rperp"] = None
    out["failed_price_queries"] = price_failures.tolist()
    out["R"] = (
        (out["Rpath"] + out["Radj"]) / 2
        if out["Rpath"] is not None and out["Radj"] is not None
        else None
    )
    out["unavailable_tasks"] = unavailable
    out["counts"] = {k: len(v) for k, v in sums.items()}
    return out
