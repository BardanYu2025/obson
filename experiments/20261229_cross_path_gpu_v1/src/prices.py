"""Record-only round trips, distance bands and local interventions."""

import io
import numpy as np
import torch
from .writer import transform, write_record, recover_record
from .inference import batch, encode_batch, decode, device, state_bytes, validate
from .data import period_rows


def encode(net, q):
    parts = []
    for i, s in enumerate(batch(len(q))):
        if i % 256 == 0 and len(q) > 256:
            print("Frozen encoder", s.start, "/", len(q), flush=True)
        parts.append(encode_batch(net, q[s]))
    return np.concatenate(parts)


def original_prices(net, z):
    return np.concatenate([decode(net, z[s]) for s in batch(len(z))])


@torch.no_grad()
def round_trip(net, z, params, linear=False):
    before = torch.from_numpy(z).to(device(net))
    saved = state_bytes(write_record(before, params, linear))
    validate(saved)
    assert np.array_equal(saved[:, :3], z[:, :3])
    rec = recover_record(torch.from_numpy(saved).to(device(net)), params, linear)
    rel = (rec[:, 3:] - before[:, 3:]).double().norm(dim=1) / before[
        :, 3:
    ].double().norm(dim=1).clamp_min(1e-15)
    worst = float(rel.max())
    if not worst < 1e-5:
        raise ValueError(f"content precision {worst}")
    return original_prices(net, rec.cpu().numpy()), worst, saved


def turns(c):
    d = np.sign(np.diff(c, axis=1))
    return d[:, :-1] * (d[:, 1:] * d[:, :-1] < 0)


def rates(p, q):
    if p.shape[1] < 3:
        return {}
    a, b = turns(q), turns(p)
    return dict(
        recall=float(
            np.count_nonzero((a == b) & (a != 0)) / max(1, np.count_nonzero(a))
        ),
        false=float(
            np.count_nonzero((a == 0) & (b != 0)) / max(1, np.count_nonzero(a == 0))
        ),
    )


def measure(p, q, tick):
    e = 1e4 * np.abs(np.log(p / q))
    good = e.max(2) < 0.5
    eligible = tick > 0
    t = tick[eligible, None, None]
    ok = (np.abs(p[eligible] - q[eligible]) / t).max(2) < 0.5
    rp = np.rint(p[eligible] / t)
    rq = np.rint(q[eligible] / t)
    bypos = good.mean(0)
    report = dict(
        n=len(q),
        tick_n=len(t),
        whole_window=float(good.all(1).mean()),
        worst=int(bypos.argmin()) + 1,
        ohlc_violations=float(
            (
                (p[:, :, 1] < np.maximum(p[:, :, 0], p[:, :, 3]))
                | (p[:, :, 2] > np.minimum(p[:, :, 0], p[:, :, 3]))
            ).mean()
        ),
        by_position=bypos.tolist(),
        raw_turn=rates(p[:, :, 3], q[:, :, 3]),
        grid_turn=rates(rp[:, :, 3], rq[:, :, 3]),
        tick_direction=float(
            (
                np.sign(np.diff(rp[:, :, 3], axis=1))
                != np.sign(np.diff(rq[:, :, 3], axis=1))
            ).mean()
        )
        if p.shape[1] > 1
        else 0.0,
    )
    for name, sl in dict(
        full=slice(None),
        far=slice(0, 128),
        middle=slice(128, -128),
        recent=slice(-128, None),
        legacy_far=slice(0, 256),
        legacy_recent=slice(-64, None),
    ).items():
        if not good[:, sl].size:
            continue
        report[name] = dict(
            mae=float(e[:, sl].mean()),
            joint=float(good[:, sl].mean()),
            tick=float(ok[:, sl].mean()),
        )
    return report, good, ok


def compare(p, base, q, tick):
    a, g, k = measure(base, q, tick)
    b, h, new_tick = measure(p, q, tick)
    limits = []
    for key in ("full", "far", "middle", "recent", "legacy_far", "legacy_recent"):
        if key not in a:
            continue
        limits.extend(
            [
                b[key]["mae"] <= a[key]["mae"] * 1.01 + 1e-4,
                b[key]["joint"] >= a[key]["joint"] - 0.0002,
                b[key]["tick"] >= a[key]["tick"] - 0.0002,
            ]
        )
    for key in ("raw_turn", "grid_turn"):
        if a[key]:
            tol = 0.01 if key == "raw_turn" else 0.001
            limits.extend(
                [
                    b[key]["recall"] >= a[key]["recall"] - tol,
                    b[key]["false"] <= a[key]["false"] + tol,
                ]
            )
    moved = float((g & ~h).mean())
    displaced = float((k & ~new_tick).mean())
    max_drift = float((np.abs(np.log(p / base)) * 1e4).max())
    limits.extend(
        [
            max_drift <= 0.01,
            moved <= 0.0002,
            displaced <= 0.0002,
            float((g & ~h).mean(0).max()) <= max(1 / len(g), 0.001),
            b["tick_direction"] <= a["tick_direction"] + 0.0005,
        ]
    )
    return dict(
        original=a,
        reloaded=b,
        new_failure=moved,
        new_tick_failure=displaced,
        max_drift_bp=max_drift,
        passed=all(limits),
    )


def interventions(w, worst):
    # Disjoint fields with 00, 10, 01, 11. Local edit either extends a wick or transfers
    # the same length from another wick. Transfer keeps range sum, gaps and anchor.
    tick = w.tick
    q = w.price
    assert q.shape[1] == 512 and (tick > 0).all()
    out = {}
    for band, pos in [("far", 12), ("middle", 244), ("recent", 495), ("weak", worst)]:
        for field, sign in ((1, 1), (2, -1)):
            for count in (1, 4):
                for neutral in (False, True):
                    key = f"{band}-{field}-{count}-" + (
                        "transfer" if neutral else "extend"
                    )
                    other = (pos + 256) % 512
                    free = sign * (
                        q[:, :, field]
                        - (np.maximum if field == 1 else np.minimum)(
                            q[:, :, 0], q[:, :, 3]
                        )
                    )
                    free[:, [pos, other]] = -1
                    # Preserve the sum of log ranges, not the absolute tick count.
                    # Reserve donor headroom for the larger of the two proportional edits.
                    safe = q.min((1, 2)) > count * tick
                    headroom = (
                        count
                        * tick
                        / np.maximum(
                            q[:, [pos, other], field].min(1) + sign * count * tick, tick
                        )
                    )
                    ok = (free > headroom[:, None] * q[:, :, field]) & safe[:, None]
                    idx = np.flatnonzero(
                        (ok.sum(1) >= 2) if neutral else (q.min((1, 2)) > count * tick)
                    )
                    if not len(idx):
                        raise ValueError("no eligible edits " + key)
                    ids = idx[
                        np.linspace(0, len(idx) - 1, min(16, len(idx)), dtype=int)
                    ]
                    rows = np.repeat(q[ids, None], 4, axis=1)
                    for i, j in enumerate(ids):
                        if neutral:
                            donors = np.flatnonzero(ok[j])[:2]
                        for m, (v, target) in enumerate(
                            [([1, 3], pos), ([2, 3], other)]
                        ):
                            rows[i, v, target, field] += sign * count * tick[j]
                            if neutral:
                                old = q[j, target, field]
                                rows[i, v, donors[m], field] *= old / (
                                    old + sign * count * tick[j]
                                )
                    if (rows <= 0).any():
                        raise ValueError(key)
                    out[key] = (rows, ids, pos, field, count, neutral)
    return out


def interaction(x):
    return (x[:, 0] - x[:, 1] - x[:, 2] + x[:, 3]) / 4


def numerical(z, params, saved=None):
    mu, rms, mats = params
    x = (z[:, :, 3:].double() - mu) / rms
    y = transform(x, mats)
    ref = interaction(y)
    # Production arithmetic is double up to actual FP32 storage; no change of precision on failure.
    rounded = interaction(
        y.float().double() if saved is None else saved[:, :, 3:].double()
    )
    norm = ref.norm(dim=1)
    diff = (ref - rounded).norm(dim=1)
    rel = diff[norm > 0] / norm[norm > 0]
    return dict(
        zero=int((norm == 0).sum()),
        minimum=float(norm.min()),
        median=float(rel.quantile(0.5)) if len(rel) else None,
        p95=float(rel.quantile(0.95)) if len(rel) else None,
        worst_abs=float(diff.max()),
        max_relative=float(rel.max()) if len(rel) else None,
    )


def signal_examples(net, w, worst):
    cases = {}

    for key, (rows, ids, pos, field, count, neutral) in interventions(w, worst).items():
        z = encode(net, rows.reshape(-1, 512, 4))
        base = original_prices(net, z).reshape(rows.shape)
        if neutral:
            np.testing.assert_allclose(
                np.ptp(z[:, 2].reshape(-1, 4), axis=1), 0, atol=2e-5
            )
        cases[key] = (z, base, ids, pos, field, rows, w.tick[ids])
    return cases


def signal_score(net, cases, params):
    out = {}
    for key, (z, base, ids, pos, field, rows, tick) in cases.items():
        pred, rel, saved = round_trip(net, z, params)
        zt = torch.from_numpy(z).to(device(net)).reshape(len(ids), 4, -1)
        v = numerical(zt, params, torch.from_numpy(saved).to(zt.device).reshape_as(zt))

        def response(a):
            return (a[:, 1, pos, field] - a[:, 0, pos, field]) / tick

        change = response(pred.reshape(rows.shape)) - response(base)
        actual = response(rows)
        v.update(
            n=len(ids),
            record_worst=rel,
            mean_new_error_ticks=float(
                np.abs(response(pred.reshape(rows.shape)) - actual).mean()
            ),
            mean_old_error_ticks=float(np.abs(response(base) - actual).mean()),
            max_change_ticks=float(abs(change).max()),
        )
        v["passed"] = bool(
            v["median"] is not None
            and v["median"] <= 0.1
            and v["max_change_ticks"] <= 0.05
        )
        out[key] = v
    return out


def price_gate(net, panels, params):
    reports = {}
    for name, (w, z, old) in panels.items():
        new, err, _ = round_trip(net, z, params)
        reports[name] = dict(relative=err, **compare(new, old, w.price, w.tick))
    return reports


def compare_parent(panel, w, old, name):
    key = "dev" if name == "1" else "dev" + name
    ids = np.array([r[2] for r in panel.rows[key]])
    with np.load(io.BytesIO(panel.native[name]), allow_pickle=False) as previous:
        for k, v in [("ids", ids), ("blocks", w.blocks), ("ticks", w.tick)]:
            np.testing.assert_array_equal(v, previous[k])
        e = np.abs(np.log(old / w.price)) * 1e4
        drift = float(abs(e.mean((1, 2)) - previous["mae"][:, 0]).max())
        miss = float(abs((e.max(2) < 0.5).mean(1) - previous["per"][:, 1]).mean())
        if not (drift <= 0.001 and miss <= 1.0e-5):
            raise ValueError(("original price replay failed", name, drift, miss))
        return dict(max_mae_drift_bp=drift, mean_joint_drift=miss)


def prices(net, panel, phase, params, dev_z=None):
    result = {}
    for name, w in period_rows(panel, phase):
        print("Checking record-only recovery", phase, name, len(w), flush=True)
        z = dev_z if name == "1" and dev_z is not None else encode(net, w.price)
        old = original_prices(net, z)
        replay = compare_parent(panel, w, old, name) if phase == "formal" else None
        for arm, m in params.items():
            result.setdefault(arm, {})[name] = price_gate(net, {name: (w, z, old)}, m)[
                name
            ]
            result[arm][name]["baseline"] = replay
        if name == "1":
            valid = w.take(
                np.random.default_rng(4412).choice(
                    np.flatnonzero(w.tick > 0), 64, replace=False
                )
            )
            for n in (1, 7, 64, 511):
                short = valid.take(slice(None))
                short.price = short.price[:, -n:].copy()
                zz = encode(net, short.price)
                pp = original_prices(net, zz)
                key = f"short{n}"
                for arm, m in params.items():
                    result[arm][key] = price_gate(net, {key: (short, zz, pp)}, m)[key]
    return result


def prepare_signals(net, w, z):
    ok = np.flatnonzero(w.tick > 0)
    usable = w.take(ok)
    first = ok[np.linspace(0, len(ok) - 1, 128, dtype=int)]
    truth = w.price[first]
    origin = original_prices(net, z[first])
    weakest = int(np.abs(np.log(origin / truth)).mean((0, 2)).argmax())
    return weakest, signal_examples(net, usable, weakest)


def guards(folder, net, cases, panel, m, phase, dz=None):
    from .identity import save

    weakest, signals = cases
    effects = signal_score(net, signals, m["joint"])
    save(folder / "signals.json", dict(weakest=weakest + 1, tests=effects))
    if not all(v["passed"] for v in effects.values()):
        failed = [k for k, v in effects.items() if not v["passed"]]
        raise ValueError(
            f"Weak signal gate failed: {failed}. See {folder}/signals.json"
        )
    price = prices(net, panel, phase, m, dz)
    save(folder / "price.json", price)
    if not all(row["passed"] for rows in price.values() for row in rows.values()):
        raise ValueError(f"Price protection failed. See {folder}/price.json")
    return dict(
        weakest=weakest + 1,
        worst_median=max(v["median"] for v in effects.values()),
        worst_drift=max(r["max_drift_bp"] for a in price.values() for r in a.values()),
    )
