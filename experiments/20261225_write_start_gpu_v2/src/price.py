"""Paired price protection, fixed original panel and independent interventions."""

import numpy as np
from .identity import CFG
from .metrics import decide, measure, paired, stratify
from .inference import panel, read_batch, batch, decode, trace_pair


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
    change = np.linalg.norm(z2.astype("f8") - z, axis=1) / np.maximum(
        1e-30, np.linalg.norm(z.astype("f8"), axis=1)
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


def interventions(net, q, tick):
    rows = np.flatnonzero(tick > 0)
    n = q.shape[1]
    row, where = positions(n, len(rows))
    stats = {side: np.zeros((n, 9)) for side in ("upper", "lower")}
    for s in batch(len(row)):
        j = rows[row[s]]
        pos = where[s]
        clean = q[j]
        ref = read_batch(net, clean)
        for field, sign, side in [(1, 1, "upper"), (2, -1, "lower")]:
            alt = clean.copy()
            amount = tick[j] * sign
            alt[np.arange(len(j)), pos, field] += amount
            if alt.min() <= 0:
                raise ValueError("invalid tick")
            mod = read_batch(net, alt)
            vals = wick_counts(
                ref["model"],
                ref["state"][:, 3:],
                mod["model"],
                mod["state"][:, 3:],
                np.ones(len(j), bool),
                pos,
                field,
                amount,
            )
            np.add.at(stats[side], pos, vals)
    result = {}
    for side, a in stats.items():
        r = a[:, 1] / np.maximum(1, a[:, 0])
        result[side] = dict(
            required=True,
            min_count=int(a[:, 0].min()),
            worst_rate=float(r.min()),
            worst_position=int(r.argmin() + 1),
            overall=float(a[:, 1].sum() / a[:, 0].sum()),
            by_position=a.tolist(),
        )
    return result


def core(net, zero, data, folder):
    q, tick = data.arrays(data.core)
    report = dict(scores={}, interventions={})
    samples = {}
    for n in CFG["lengths"]:
        for tag in ["prefix", "suffix"] if n != 512 else ["prefix"]:
            key = f"{tag}-{n}"
            x = q[:, :n] if tag == "prefix" else q[:, -n:]
            out = panel(net, x)
            z = out["state"]

            def control(c):
                return np.concatenate([decode(net, c[s]) for s in batch(len(c))])

            base = z.copy()
            base[:, 3:] = 0
            perm = z.copy()
            perm[:, 3:] = np.roll(z[:, 3:], len(q) // 2, 0)
            controls = dict(
                flat=np.broadcast_to(x[:, :1, :1].astype("f4").astype("f8"), x.shape),
                norm=control(base),
                swap=control(perm),
                zero_step=panel(zero, x)["model"],
            )
            per, scores = {}, {}
            for name, p in dict(model=out["model"], **controls).items():
                scores[name], per[name], _ = measure(
                    x, p, np.full(len(x), n), tick, name == "model"
                )
            scores["model"]["strata"] = stratify(data.core, per["model"])
            report["scores"][key] = dict(**scores, paired=paired(data.core, per))
            for side, r in interventions(net, x, tick).items():
                report["interventions"][key + "-" + side] = r
            samples[key] = per["model"]
            if n == 512:
                samples.update(
                    truth=q,
                    reconstruction=out["model"],
                    state=z,
                    ticks=tick,
                    rows=np.asarray(data.core, dtype=str),
                )
            print("Scored", key, flush=True)
    np.savez(folder / "core.npz", **samples)
    report["decision"] = decide(report, data.support)
    report["support"] = data.support
    return report


def cold(net, data, k):
    out = {}
    for lo, hi in [(1, 1), (2, 15), (16, 63), (64, 255), (256, 511)]:
        rows = [r for r in data.short["development", k] if lo <= r[4] <= hi]
        if not rows:
            continue
        stats = []
        for s in batch(len(rows), CFG["panel_batch"]):
            part = rows[s]
            length = np.array([r[4] for r in part])
            age = np.arange(hi - 1, -1, -1)
            valid = age < length[:, None]
            ix = np.array([r[2] for r in part])[:, None] + np.maximum(
                length[:, None] - 1 - age, 0
            )
            q = data.tape[ix, 1:] / 1e4
            p = read_batch(net, q, length)["model"]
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


def follow(net, data, folder):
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
                diff, (p1, p2), _ = trace_pair(net, x, y)
                d = p2 - p1
                effect = d[:, i, field] / amount
                d[:, i, field] = 0
                spill = np.max(abs(d), axis=(1, 2)) / abs(amount)
                results.append(
                    np.column_stack(
                        [
                            np.arange(len(q))[s],
                            np.full(len(x), end),
                            np.full(len(x), field),
                            effect,
                            spill,
                            diff,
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
            "input",
            "hidden",
            *[f"fold{i}" for i in range(1, 7)],
            "content",
        ],
    )


def monitor_data(data):
    found = []
    for p, c, k, part, u, n in data.runs:
        if part != "train" or k != 1 or n < 513 or not data.ticks.get(c):
            continue
        x = data.tape[u : u + 513, 1:] / 1e4
        t = data.ticks[c]
        if np.max(abs(x / t - np.rint(x / t))) >= 1e-6 or x.min() <= t:
            continue
        # Fixed-scale counterexample transfers a log-price increment between two highs.
        if (x[:512, 1] > np.maximum(x[:512, 0], x[:512, 3])).sum() < 2:
            continue
        if any(a[0] == p for a in found):
            continue
        found.append((p, u, t, x))
        if len(found) == 8:
            break
    assert len(found) == 8
    return (
        np.stack([a[3] for a in found]),
        np.array([a[2] for a in found]),
        [a[1] for a in found],
    )


def monitor(net, source, step):
    q, tick, starts = source
    report = {}
    for start, end in [
        (0, 95),
        (0, 128),
        (0, 256),
        (0, 512),
        (1, 513),
        (384, 512),
        (256, 512),
    ]:
        x = q[:, start:end]
        j = 94 - start if start <= 94 else 416 - start
        v = read_batch(net, x)["model"]
        err = abs(1e4 * np.log(v / x))
        m = measure(x, v, np.full(len(x), end - start), tick)[0]
        row = dict(
            mae=[float(a.mean()) for a in (err, err[:, :64], err[:, -64:])],
            original_position=int(start + j + 1),
            joint=m["joint"],
            turn=m["turns"]["all"],
        )
        for f, sign in ((1, 1), (2, -1)):
            y = x.copy()
            y[:, j, f] += sign * tick
            norms, (a, b), _ = trace_pair(net, x, y)
            d = (b - a) / (sign * tick[:, None, None])
            response = d[:, j, f].copy()
            d[:, j, f] = 0
            row[str(f)] = dict(
                layers=norms.tolist(),
                response=response.tolist(),
                spill=abs(d).max((1, 2)).tolist(),
            )
        report[f"{start + 1}-{end}"] = row
    # A second, recent absolute address is common to both suffixes and the whole window.
    for start, end in ((0, 512), (1, 513)):
        x = q[:, start:end]
        j = 416 - start
        y = x.copy()
        y[:, j, 1] += tick
        norms, (a, b), _ = trace_pair(net, x, y)
        diff = (b - a) / tick[:, None, None]
        moved = diff[:, j, 1].copy()
        diff[:, j, 1] = 0.0
        report[f"{start + 1}-{end}"]["recent_417"] = dict(
            layers=norms.tolist(),
            response=moved.tolist(),
            spill=abs(diff).max((1, 2)).tolist(),
        )
    x = q[:, :512]
    y = x.copy()
    other = []
    for i, z in enumerate(x):
        room = np.log(z[:, 1] / np.maximum(z[:, 0], z[:, 3]))
        room[94] = 0
        j = int(room.argmax())
        r = min(room[j] / 2, np.log1p(tick[i] / z[94, 1]))
        y[i, 94, 1] *= np.exp(r)
        y[i, j, 1] *= np.exp(-r)
        other.append(j + 1)
    change, (a, b), (m, n) = trace_pair(net, x, y)
    assert np.array_equal(m, n)
    return dict(
        step=step,
        starts=starts,
        views=report,
        balanced=dict(
            layers=change.tolist(),
            other=other,
            response=((b - a)[:, 94, 1] / (y - x)[:, 94, 1]).tolist(),
        ),
    )
