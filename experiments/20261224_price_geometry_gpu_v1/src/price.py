"""Paired price protection, fixed original panel and independent interventions."""

import numpy as np
import torch
from .identity import CFG
from .metrics import decide, measure, paired, stratify
from .inference import panel, read_batch, batch, array, initial, device, Precision
from .net import independent


def positions(n, size):
    # One row of the design for each eligible mother, independent of OHLC and model.
    fixed = [0, 1, 2, n // 2, n - 2, n - 1]
    cycles = min(n, 32)
    offset = np.arange(size)[:, None] * cycles + np.arange(cycles)
    base = np.broadcast_to(np.array(fixed), (size, len(fixed)))
    total = np.concatenate((base, offset % n), axis=1)
    row = np.broadcast_to(np.arange(size)[:, None], total.shape)
    return np.unique(np.stack((row.ravel(), total.ravel()), axis=1), axis=0).T


def wick_counts(x, z, y, z2, ok, i, f, amount):
    # Use the actual level displacement (signed) in quote units. No rounding.
    r = np.arange(len(x))
    delta = y - x
    effect = delta[r, i, f] / amount
    delta[r, i, f] = 0.0
    spill = np.max(np.abs(delta), axis=(1, 2)) / np.abs(amount)
    hit = ok & (effect >= 0.5) & (effect <= 1.5) & (spill < 0.5)
    change = np.linalg.norm(z2.astype("f8") - z, axis=1) / np.linalg.norm(
        z.astype("f8"), axis=1
    )
    return np.stack(
        (
            np.ones(len(x)),
            hit,
            ~ok,
            ok & (effect < 0.5),
            ok & (effect > 1.5),
            ok & (effect <= 0),
            ok & (spill >= 0.5),
            (z == z2).all(1),
            change,
        ),
        axis=1,
    )


def interventions(net, q, tick, precision, small=False):
    rows = np.flatnonzero(tick > 0)
    n = q.shape[1]
    if small:
        row = np.arange(len(rows))
        where = (row * 13) % n
    else:
        row, where = positions(n, len(rows))
    res = {}
    for field, sign, side in [(1, 1, "upper"), (2, -1, "lower")]:
        stats = {tag: np.zeros((n, 9)) for tag in ["model", "base"]}
        for s in batch(len(row)):
            j = rows[row[s]]
            pos = where[s]
            clean = q[j]
            alt = clean.copy()
            move = tick[j] * sign
            alt[np.arange(len(j)), pos, field] += move
            if alt.min() <= 0:
                raise ValueError("infeasible quote")
            ref = read_batch(net, clean, precision, features=True)
            mod = read_batch(net, alt, precision, features=True)
            for tag, a in stats.items():
                z = "learned" if tag == "model" else "direct"
                vals = wick_counts(
                    ref[tag],
                    ref[z],
                    mod[tag],
                    mod[z],
                    np.ones(len(j), bool),
                    pos,
                    field,
                    move,
                )
                np.add.at(a, pos, vals)
        for tag, a in stats.items():
            rate = a[:, 1] / np.maximum(1, a[:, 0])
            res[tag, side] = dict(
                required=True,
                min_count=int(a[:, 0].min()),
                worst_rate=float(rate.min()),
                worst_position=int(rate.argmin() + 1),
                overall=float(a[:, 1].sum() / max(1, a[:, 0].sum())),
                by_position=None if small else a.tolist(),
            )
    return res


@torch.no_grad()
def core(net, zero, data, precision, folder):
    q, tick = data.arrays(data.core)
    reports = {a: dict(scores={}, interventions={}) for a in ["model", "base"]}
    samples = {}
    for n in CFG["lengths"]:
        for tag in ["prefix", "suffix"] if n != 512 else ["prefix"]:
            key = f"{tag}-{n}"
            x = q[:, :n] if tag == "prefix" else q[:, -n:]
            out = panel(net, x, precision)
            state = out["state"]

            def control(z):
                return np.concatenate(
                    [
                        array(
                            independent(
                                net, torch.as_tensor(z[s], device=device(net)), n
                            )[2]
                        )
                        for s in batch(len(z))
                    ]
                )

            swap = state.copy()
            swap[:, 2:] = np.roll(state[:, 2:], len(q) // 2, axis=0)
            anchor = state.copy()
            anchor[:, 2:] = 0
            base = dict(
                flat=np.broadcast_to(x[:, :1, :1].astype("f4").astype("f8"), x.shape),
                zero_step=initial(zero, x, True),
                norm=control(anchor),
                swap=control(swap),
            )
            scores = {}
            per = {}
            lengths = np.full(len(x), n)
            for name, p in base.items():
                scores[name], per[name], _ = measure(x, p, lengths, tick)
            changes = interventions(net, x, tick, precision)
            for a, r in reports.items():
                v, z, _ = measure(x, out[a], lengths, tick, True)
                v["strata"] = stratify(data.core, z)
                r["scores"][key] = dict(
                    model=v, **scores, paired=paired(data.core, dict(model=z, **per))
                )
                for side in ("upper", "lower"):
                    r["interventions"][key + "-" + side] = changes[a, side]
                samples[key + "-" + a] = z
            if n == 512:
                samples.update(
                    truth=q,
                    reconstruction=out["model"],
                    state=state,
                    ticks=tick,
                    rows=np.asarray(data.core, dtype=str),
                )
            print("Scored", key, flush=True)
    np.savez(folder / "core.npz", **samples)
    decisions = {a: decide(v, data.support) for a, v in reports.items()}
    lost = []
    for k, row in decisions["base"]["by_view"].items():
        new = decisions["model"]["by_view"][k]
        for name, ok in row["gates"].items():
            if ok and not new["gates"][name]:
                lost.append(k + "/" + name)
    for k, w in reports["base"]["interventions"].items():
        if w["worst_rate"] >= 0.5 > reports["model"]["interventions"][k]["worst_rate"]:
            lost.append(k)
    return dict(readers=reports, decisions=decisions, lost=lost, support=data.support)


def cold(net, data, k, precision):
    out = {}
    for lo, hi in [(1, 1), (2, 15), (16, 63), (64, 255), (256, 511)]:
        rows = [r for r in data.short["development", k] if lo <= r[4] <= hi]
        if not rows:
            continue
        stats = []
        for s in batch(len(rows), min(512, 16384 // hi)):
            part = rows[s]
            length = np.array([r[4] for r in part])
            age = np.arange(hi - 1, -1, -1)
            valid = age < length[:, None]
            ix = np.array([r[2] for r in part])[:, None] + np.maximum(
                length[:, None] - 1 - age, 0
            )
            q = data.tape[ix, 1:] / 1e4
            p = read_batch(net, q, precision, length)["model"]
            err = np.abs(np.log(p / q)) * 1e4
            hit = (err.max(-1) < 0.5) & valid
            stats.append(
                [
                    len(q),
                    valid.sum(),
                    hit.sum(),
                    (hit | ~valid).all(1).sum(),
                    *err[valid].sum(0),
                ]
            )
        n, total, hit, complete, *error = np.sum(stats, 0)
        out[f"{lo}-{hi}"] = dict(
            n=int(n),
            bars=int(total),
            joint=float(hit / total),
            all_window=float(complete / n),
            mae_bp=(np.array(error) / total).tolist(),
        )
    return out


def follow(net, data, precision, folder):
    # One deterministic eligible 513-bar start per block. Compare exactly the same wick through each close.
    chosen = {}
    for r in data.full["development", 1]:
        left = data.lookup[r[1], int(data.tape[r[2], 0])][1]
        if left >= 513 and r[1] in data.ticks:
            chosen.setdefault(r[3], r)
    rows = list(chosen.values())
    q, ticks = data.arrays(rows, 513)
    if not (ticks > 0).all():
        raise ValueError("trace off tick grid")
    results = []
    for end in range(95, 514):
        start = max(0, end - 512)
        i = 94 - start
        for field, sign in [(1, 1), (2, -1)]:
            for s in batch(len(q), 16):
                x = q[s, start:end].copy()
                amount = ticks[s] * sign
                y = x.copy()
                y[:, i, field] += amount
                v = read_batch(net, x, precision, trace=True)
                w = read_batch(net, y, precision, trace=True)
                d = w["model"] - v["model"]
                effect = d[:, i, field] / amount
                d[:, i, field] = 0
                spill = np.max(np.abs(d), axis=(1, 2)) / abs(amount)
                norms = [
                    np.linalg.norm((w[key] - v[key]).reshape(len(x), -1), axis=1)
                    for key in ["layer0", "layer1", "layer2", "state"]
                ]
                results.append(
                    np.column_stack(
                        [
                            np.arange(len(q))[s],
                            np.full(len(x), end),
                            np.full(len(x), field),
                            effect,
                            spill,
                            *norms,
                        ]
                    )
                )
    np.savez(
        folder / "trace.npz",
        rows=np.asarray(rows, dtype=str),
        results=np.concatenate(results),
    )
    return dict(
        blocks=len(rows),
        samples=sum(map(len, results)),
        columns=[
            "window",
            "end",
            "field",
            "response",
            "spill",
            "lift",
            "path",
            "dual",
            "state",
        ],
    )


def monitor(net, data, which, folder, step):
    from .readout import labels, oof
    from .inference import relation_metrics
    from .train import ARMS

    precision = Precision()
    rows = data.full[which, 1]
    if which == "train":
        rows = rows[:: max(1, len(rows) // 128)][:128]
    q, t = data.arrays(rows)
    result = panel(net, q, precision, True)
    report, _, _ = measure(q, result["model"], np.full(len(q), 512), t, True)
    sel = np.flatnonzero(t > 0)
    sel = sel[np.linspace(0, len(sel) - 1, min(64, len(sel)), dtype=int)]
    w = interventions(net, q[sel], t[sel], precision, True)
    report["wick_response"] = {
        name: w["model", name]["overall"] for name in ["upper", "lower"]
    }
    report["precision"] = precision.result()
    report["aux"] = relation_metrics(net, q, result, data.scale[0])
    if which == "calibration":
        cells, _ = labels(q)
        report["order"] = oof(
            {a: result[a] for a in ARMS}, cells, np.array([r[3] for r in rows])
        )
        np.savez(
            folder / f"sample-{step}.npz",
            q=q[:4],
            state=result["state"][:4],
            p=result["model"][:4],
        )
    return report
