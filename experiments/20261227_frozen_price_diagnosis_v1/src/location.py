"""Relocate the very same quote, then change exactly one field by one tick."""

import numpy as np
import torch

from .identity import CFG
from .inference import array, batch, decode, device, matrices, read_batch, state_bytes
from .model import relative
from .price import PINS, gaps

# Zero based. The last slot has only one adjacent control.
POSITIONS = sorted({int(p + j) for p in PINS for j in (-1, 0, 1) if p + j < 512})
LAYERS = (
    ["input", "start"]
    + [f"encoder_{j + 1}" for j in range(6)]
    + ["time"]
    + [f"fold_{j + 1}" for j in range(6)]
    + ["content", "expanded"]
    + [f"reader_{j + 1}" for j in range(6)]
    + ["quote_bp"]
)


def relocating(data, rows, ids):
    loc = np.array([rows[i][2] for i in ids])
    ix = loc[:, None] + np.arange(513)
    return data.tape[ix, 1:] / 1e4


def compare(q, p, r):
    # Bar j in [1,512] occupies slot j-1 in [2,513] (zero-based array indexing).
    old = 1.0e4 * np.log(p[:, 1:] / q[:, 1:512])
    new = 1.0e4 * np.log(r[:, :-1] / q[:, 1:512])
    assert np.isfinite(old).all() and np.isfinite(new).all()
    return np.stack([old, new], 2)


def shifts(net, data, rows, ids, folder, key):
    out = []
    full = []
    for s in batch(len(ids)):
        q = relocating(data, rows, ids[s])
        p = read_batch(net, q[:, :512])["model"]
        r = read_batch(net, q[:, 1:])["model"]
        out.append(compare(q, p, r))
        full.append(
            np.column_stack(
                [
                    np.abs(1e4 * np.log(a / b)).mean((1, 2))
                    for a, b in [(p, q[:, :512]), (r, q[:, 1:])]
                ]
            )
        )
    e = np.concatenate(out)
    worst = np.abs(e).max(-1)
    whole = np.concatenate(full)
    shared = np.abs(e).mean((1, 3))
    miss = (worst >= 0.5).mean(1)
    metrics = ["shared_511_mae", "shared_511_miss", "full_512_mae"]
    changes = np.column_stack([m[:, 1] - m[:, 0] for m in (shared, miss, whole)])
    report = dict(shift_minus_original=dict(zip(metrics, changes.mean(0).tolist())))
    for p in PINS:
        for j in (-1, 1):
            if p + j >= 512:
                continue
            x, y = worst[:, p - 1, :].T if j < 0 else worst[:, p, ::-1].T
            report[f"{p + 1}_vs_{p + j + 1}"] = dict(
                n=len(x),
                pinned_only=int(((x >= 0.5) & (y < 0.5)).sum()),
                neighbor_only=int(((x < 0.5) & (y >= 0.5)).sum()),
                both=int(((x >= 0.5) & (y >= 0.5)).sum()),
                mae_max=[float(x.mean()), float(y.mean())],
                median_delta=float(np.median(x - y)),
            )
    np.savez_compressed(
        folder / f"shift-{key}.npz",
        ids=ids,
        changes=changes,
        old_new_mean_max=worst.mean(0),
        per_bar_fail=worst >= 0.5,
        focus=e[:, np.unique([v for p in PINS for v in (p - 1, p) if v < 511])],
    )
    return (
        report,
        dict(values=changes, blocks=np.array([rows[i][3] for i in ids])),
        metrics,
    )


def alter(q, tick, pos, field):
    y = q.copy()
    if field == 1:
        amount = tick
    elif field == 2:
        amount = -tick
    else:
        # Stay on grid and strictly inside or on the original H/L envelope.
        value = q[:, pos, field]
        amount = np.where(
            value + tick <= q[:, pos, 1] + tick * 1e-7,
            tick,
            np.where(value - tick >= q[:, pos, 2] - tick * 1e-7, -tick, 0.0),
        )
    y[:, pos, field] += amount
    if (y[:, pos, 2] <= 0).any():
        raise ValueError("nonpositive low")
    return y, amount


@torch.no_grad()
def trace(net, q, y):
    """Hooks measure changes in actual forward passes. The only bridge is serialized z."""
    both = np.concatenate([q, y])
    n = len(both)
    dev = device(net)
    lens = torch.full((n,), 512, device=dev)
    x, valid, anchor, scale = relative(torch.as_tensor(both, device=dev), lens)
    m = matrices(net)
    norms = []

    def difference(u):
        left, right = u.chunk(2)
        norms.append(array((right - left).flatten(1).norm(dim=1)))

    def watch(mod, args, out):
        difference(out)

    difference(x)
    hooks = [
        mod.register_forward_hook(watch)
        for mod in [net.start[1], *net.encoder, *net.reader]
    ]
    try:
        h = net.hidden(x, valid)
        v = m[0] @ h
        difference(v)
        for b in m[1]:
            v = v.reshape(n, -1, 1024) @ b
            difference(v)
        c = net.joint.pack(h, m)
        difference(c)
        z = state_bytes(
            torch.cat([lens.float()[:, None], anchor[:, None], scale[:, None], c], 1)
        )
        u = torch.as_tensor(z, device=dev)
        difference(net.joint.unpack(u[:, 3:], m))
        p = decode(net, z)
    finally:
        for hook in hooks:
            hook.remove()
    a, b = np.split(p, 2)
    norms.append(np.linalg.norm((1e4 * np.log(b / a)).reshape(len(q), -1), axis=1))
    assert len(norms) == len(LAYERS) and np.isfinite(norms).all()
    return b - a, np.stack(norms, 1), np.diff(np.stack(np.split(z[:, 2], 2)), axis=0)[0]


def effects(net, q, ticks, pos, field):
    y, amount = alter(q, ticks, pos, field)
    d, norms, ds = trace(net, q, y)
    valid = amount != 0
    mag = np.where(valid, amount, 1.0)
    effect = d[:, pos, field] / mag
    d[:, pos, field] = 0.0
    spill = np.max(np.abs(d), axis=(1, 2)) / np.abs(mag)
    hit = valid & (effect >= 0.5) & (effect <= 1.5) & (spill < 0.5)
    return np.column_stack((valid, hit, amount, effect, spill, ds, norms))


def impulses(net, data, rows, ids, folder, key):
    q, t = data.arrays([rows[i] for i in ids])
    assert (t > 0).all()
    out = {}
    stats = {}
    for pos in POSITIONS:
        for field in range(4):
            name = f"{pos + 1}_{'OHLC'[field]}"
            v = np.concatenate(
                [
                    effects(net, q[s], t[s], pos, field)
                    for s in batch(len(q), CFG["trace_batch"])
                ]
            )
            out[name] = v
            a = v[v[:, 0] > 0]
            stats[name] = dict(
                eligible=len(a),
                hits=int(a[:, 1].sum()),
                median_effect_spill_scale_norms=np.median(a[:, 3:], axis=0).tolist()
                if len(a)
                else None,
            )
    np.savez_compressed(folder / f"impulses-{key}.npz", ids=ids, **out)
    return stats


def position(net, data, k, sample, folder):
    result = {}
    moved = []
    for tag in ["train", "development"]:
        rows = data.full[tag, k]
        key = f"{tag}-{k}"
        report, delta, names = shifts(
            net, data, rows, sample["shift_" + tag], folder, key
        )
        moved.append(delta)
        result[tag] = dict(
            shift=report,
            impulse=impulses(net, data, rows, sample["tick_" + tag], folder, key),
        )
    ids = np.arange(len(moved[0]["values"]))
    assert len(ids) == len(moved[1]["values"])
    result["excess_shift_penalty"] = gaps(
        moved[1],
        moved[0],
        np.column_stack([ids, ids]),
        names,
        "train_minus_development",
    )
    return result


def repeated_candles(net):
    # Every slot has *identical* OHLC. Flat market levels with nonzero shadows
    # keep the original normalization valid. No product or contract metadata.
    widths = np.array([1.0, 5.0, 20.0])
    q = np.full((len(widths), 512, 4), 10000.0, dtype=np.float64)
    q[:, :, 1] += widths[:, None]
    q[:, :, 2] -= widths[:, None]
    pred = read_batch(net, q)["model"]
    e = 1e4 * np.log(pred / q)
    assert np.isfinite(e).all()
    return dict(
        half_range_quotes=widths.tolist(),
        signed_bp=e.tolist(),
        worst_slot_one_based=(np.abs(e).max(2).argmax(1) + 1).tolist(),
        median_abs_bp=np.median(np.abs(e), axis=(1, 2)).tolist(),
    )
