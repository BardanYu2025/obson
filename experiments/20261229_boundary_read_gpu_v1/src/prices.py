"""Record-only round trips, distance bands and reconstruction checks."""

import numpy as np
import torch

from .inference import batch, decode, device, encode_batch, state_bytes, validate
from .writer import recover_record, write_record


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
