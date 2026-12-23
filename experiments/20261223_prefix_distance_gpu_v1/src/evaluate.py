"""No fitting. Same start vs same end, and independent one-tick changes."""

import numpy as np
import torch

from .identity import CFG, atomic
from .inference import encode, read
from .metrics import decide, measure, paired, stratify
from .prefix import every_prefix
from .trace import bytes32, trace


def ranges(n):
    step = CFG["panel_batch"]
    for j in range(0, n, step):
        yield slice(j, j + step)


@torch.no_grad()
def states(net, q, unit, device):
    return np.concatenate(
        [
            bytes32(encode(net, torch.tensor(q[j], device=device), unit))
            for j in ranges(len(q))
        ]
    )


@torch.no_grad()
def prices(net, z, n, unit, device):
    out = []
    lens = []
    for j in ranges(len(z)):
        p, lengths = read(net, torch.tensor(z[j], device=device), unit)
        out.append(p[:, :n].flip(1).cpu().numpy())
        lens.append(lengths.cpu().numpy())
    return np.concatenate(out), np.concatenate(lens)


def op_only(q, typical):
    o, h, _low, c = np.moveaxis(q, -1, 0)
    v = np.full_like(q, o[:, 0, None, None])
    return dict(
        flat=v,
        storage=q,
        zero_wick=np.stack((o, np.maximum(o, c), np.minimum(o, c), c), -1),
        typical_wick=np.stack(
            (
                o,
                np.maximum(o, c) * np.exp(typical[0] / 1e4),
                np.minimum(o, c) * np.exp(-typical[1] / 1e4),
                c,
            ),
            -1,
        ),
    )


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


def intervene(net, q, tick, unit, device, required):
    n = q.shape[1]
    keep = np.flatnonzero(tick > 0)
    row, loc = positions(n, len(keep))
    row = keep[row]
    result = {}
    # Bounded batches, one modification at a time. Empty cells stay unqualified.
    for field, sign, label in ((1, 1, "upper"), (2, -1, "lower")):
        target = np.zeros((n, 9))
        for j in ranges(len(row)):
            r, i = row[j], loc[j]
            # Both passes use exactly the same slot, stride, shape and batch size.
            clean = q[np.resize(r, CFG["panel_batch"])].copy()
            sample = clean.copy()
            move = sign * tick[r]
            sample[np.arange(len(r)), i, field] += move
            if sample.min() <= 0:
                raise ValueError("invalid wick fixture")
            z = states(net, clean, unit, device)
            p, lens = prices(net, z, n, unit, device)
            z, p, lens = z[: len(r)], p[: len(r)], lens[: len(r)]
            zz = states(net, sample, unit, device)
            y, k = prices(net, zz, n, unit, device)
            zz, y, k = zz[: len(r)], y[: len(r)], k[: len(r)]
            vals = wick_counts(p, z, y, zz, (lens == n) & (k == n), i, field, move)
            np.add.at(target, i, vals)
        num = target[:, 0]
        rate = target[:, 1] / np.maximum(1, num)
        result[label] = dict(
            required=required,
            min_count=int(num.min()),
            worst_rate=float(rate.min()),
            worst_one_based=int(rate.argmin() + 1),
            all_rate=float(target[:, 1].sum() / max(1, num.sum())),
            columns=[
                "questions",
                "pass",
                "wrong_length",
                "weak",
                "overshoot",
                "wrong_sign_or_zero",
                "spill",
                "same_vector",
                "sum_direction_change",
            ],
            oldest_first=target.tolist(),
        )
    return result


def monitor(net, q, tick, unit, device, sample=None):
    out = {}
    for n in CFG["lengths"]:
        part = q[:, :n]
        z = states(net, part, unit, device)
        p, lengths = prices(net, z, n, unit, device)
        a, _, hits = measure(part, p, lengths, tick)
        out[str(n)] = {
            k: a[k] for k in ("joint", "length", "far", "turns", "half_tick")
        }
        live = np.isfinite(p).all(2)
        err = np.abs(np.log(p[live] / part[live])) * 10000
        oldest = max(1, n // 8)
        visible_old = live[:, :oldest]
        old_error = (
            np.abs(np.log(p[:, :oldest][visible_old] / part[:, :oldest][visible_old]))
            * 10000
        )
        out[str(n)].update(
            oldest_eighth=float(hits[:, : max(1, n // 8)].mean()),
            oldest_32nd=float(hits[:, : max(1, n // 32)].mean()),
            newest_eighth=float(hits[:, -max(1, n // 8) :].mean()),
            oldest_visible_mae_bp=float(old_error.mean()) if old_error.size else None,
            oldest_coverage=float(visible_old.mean()),
            coverage=float(live.mean()),
            length_mae=float(np.abs(lengths - n).mean()),
            visible_mae_bp=float(err.mean()),
            tick_windows=int((tick > 0).sum()),
            complete=float(
                (
                    (np.max(np.abs(np.log(p / part)), axis=(1, 2)) * 10000 < 0.5)
                    & (lengths == n)
                ).mean()
            ),
        )
    if sample is not None:
        if n != net.n:
            raise ValueError("expected final view at full length")
        with atomic(sample) as tmp:
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f, truth=part[:4], readback=p[:4], lengths=lengths[:4]
                )
    # Fixed 32-window curves, full length only for the extra interventions.
    full = intervene(net, part, tick, unit, device, False)
    out[str(net.n)]["response"] = {
        name: v["all_rate"] if (tick > 0).any() else None for name, v in full.items()
    }
    return out


def angles(net, z, part, n, unit, device):
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    swapped = np.roll(z, len(z) // 2, axis=0)
    swapped = swapped / np.linalg.norm(swapped, axis=1, keepdims=True) * norm
    same = np.zeros_like(z)
    same[:, 0] = norm[:, 0]
    return {
        name: prices(net, a, n, unit, device)
        for name, a in [("norm", same), ("swap", swapped)]
    }


def evaluate(net, initial, q, tick, rows, unit, typical, device, support, folder=None):
    result = {
        "scores": {},
        "interventions": {},
        "survival": {},
        "level_unit_bp": unit,
        "eligible_ticks": int((tick > 0).sum()),
        "typical_upper_lower_bp": list(typical),
    }
    examples = {"q": q, "tick": tick}
    last = None
    for n in CFG["lengths"]:
        for label in ["prefix", "suffix"] if n < net.n else ["prefix"]:
            view = f"{label}-{n}"
            part = q[:, :n] if label == "prefix" else q[:, -n:]
            z = states(net, part, unit, device)
            p, lengths = prices(net, z, n, unit, device)
            stats, per, ok = measure(part, p, lengths, tick, True)
            stats["strata"] = stratify(rows, per)
            scores = {"model": stats}
            base = {"model": per}
            controls = angles(net, z, part, n, unit, device)
            controls["zero_step"] = prices(
                initial, states(initial, part, unit, device), n, unit, device
            )
            for name, v in op_only(part, typical).items():
                controls[name] = (v, np.full(len(v), n))
            for name, (v, k) in controls.items():
                a, r, _ = measure(part, v, k, tick)
                scores[name] = a
                base[name] = r
            scores["paired"] = paired(rows, base)
            if n == net.n:
                result["earliest_at_last"] = (
                    ok[:, : max(1, n // 8)].mean(axis=1).tolist()
                )
            result["scores"][view] = scores
            if label == "prefix":
                if last is not None:
                    before, prev = last
                    result["survival"][f"{prev}-{n}"] = dict(
                        common=int(before.size),
                        formerly_right=int(before.sum()),
                        now_wrong=int((before & ~ok[:, :prev]).sum()),
                        now_right=int((~before & ok[:, :prev]).sum()),
                        first_lost=int((before[:, 0] & ~ok[:, 0]).sum()),
                    )
                last = (ok, n)
            detail = intervene(net, part, tick, unit, device, True)
            result["interventions"].update(
                {f"{view}-{k}": r for k, r in detail.items()}
            )
            examples.update(
                {f"{view}-z": z, f"{view}-quote": p, f"{view}-length": lengths}
            )
            print(
                view,
                "joint/far/turn",
                stats["joint"],
                stats["far"],
                stats["turns"]["all"]["recall"],
                flush=True,
            )
    result["same_history"] = trace(net, q, tick, rows, unit, device, folder)
    census = every_prefix(net, q, tick, unit, device, folder, states, prices)
    result["prefix_census"] = census
    result["decision"] = decide(result, support)
    result["decision"]["all_bars_of_all_prefixes"] = census["all_bars_of_all_prefixes"]
    if folder is not None:
        for name, limit in [("observations", len(q)), ("examples", min(len(q), 8))]:
            with atomic(folder / f"{name}.npz") as tmp:
                with tmp.open("wb") as f:
                    np.savez(f, **{k: v[:limit] for k, v in examples.items()})
    return result
