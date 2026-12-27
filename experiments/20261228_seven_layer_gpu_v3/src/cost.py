"""Time an unrelated head and stress the real maximum library before issuing a plan."""

import math
import torch
from .runtime import clock, GIB
from .ladder import DESIGN
from .identity import CFG
from .horizon import H
from .inference import encode_batch
from .readers import neighbors, fit, predict, standardize, fixed_predictions
from . import budget


def counts():
    sizes = DESIGN["expected"]["sizes"]
    fits = 13 + 6 * (len(CFG["arms"]) - 1)
    original = (
        sum(
            math.ceil(s[str(h)][0] / DESIGN["batch"]) for s in sizes.values() for h in H
        )
        * DESIGN["marks"][-1]
    )
    extra = (len(budget.POOLS) - 1) * sum(
        len(budget.layout(sizes["large"][str(h)][0])[1]) for h in H
    )
    return fits * original, fits * extra


def parity(dev):
    """Guard the old, separately selected 16-pass result against a changed RNG or fit."""
    g = torch.Generator(device=dev).manual_seed(273)
    n = 48 * 512 + 37
    x = torch.randn(n + 203, 15, device=dev, generator=g)
    y = torch.rand(n + 203, 5, device=dev, generator=g)
    y[:, :3] = y[:, :3].softmax(1)
    args = (x[:n], y[:n], x[n : n + 100], y[n : n + 100], 1)
    old = fit(*args)
    before, _ = predict(old, x[-32:])
    snapshots = {}
    new = fit(*args, schedule=budget.stream(n, n, 1, dev), snapshots=snapshots)
    fixed_predictions(
        new,
        snapshots,
        x[:n],
        y[:n],
        x[n : n + 100],
        y[n : n + 100],
        x[-103:-32],
        y[-103:-32],
        x[-32:],
    )
    after, _ = predict(new, x[-32:])
    if old[-1] != new[-1] or any(not torch.equal(before[k], after[k]) for k in before):
        raise ValueError("legacy training, selection, or prediction changed")
    for key, state in old[1].items():
        for k, t in state.items():
            if not torch.equal(t, new[1][key][k]):
                raise ValueError("legacy checkpoint changed")
    return dict(
        legacy_matches=True,
        observed=list(snapshots),
        steps=new[-1]["curve"][-1]["updates"],
    )


def synthetic(dev):
    sizes = DESIGN["expected"]["sizes"]
    n = max(s[str(h)][0] for s in sizes.values() for h in H)
    g = torch.Generator(device=dev).manual_seed(990)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    x = torch.empty((n, 4094), device=dev).normal_(generator=g)
    y = torch.rand((n, 5), device=dev, generator=g)
    y[:, :3] = y[:, :3].softmax(1)
    val = torch.randn(1373, 4094, device=dev, generator=g)
    test = torch.randn(14110, 4094, device=dev, generator=g)
    norm, _ = standardize(x, val, test, [t[:, -1].clone() for t in (x, val, test)])
    z = torch.cat([y, y.flip(0)], 1)
    neighbors(x, test[:128], z, True, False)
    t = clock(dev)
    result = neighbors(x, test[:1024], z, True, False)
    search = clock(dev) - t
    if not torch.isfinite(result).all():
        raise ValueError("retrieval pilot")
    norm()
    truth = y[: len(val)].roll(37, 0)
    # Isolate one-time AdamW setup from steady-state extrapolation.
    fit(x[:1024, :-1], y[:1024], val[:128, :-1], truth[:128], 1)
    t = clock(dev)
    trained = fit(x[:8192], y[:8192], val, truth, 1)
    out, _ = predict(trained, test)
    seconds = clock(dev) - t
    if any(not torch.isfinite(v).all() for v in out.values()):
        raise ValueError("forecast pilot")
    legacy = parity(dev)
    # 13 real or permuted sources for A plus 6 each for the other two.
    # Nearest-neighbour votes for shuffled labels share the same similarity matrix.
    queries = 11 + 4 * (len(CFG["arms"]) - 1)
    original, extra = counts()
    # Time the new path separately, including snapshots and a full-library read.
    # Use artificial values only. No learned model or actual price enters this fit.
    small = 1370
    order, signature = budget.stream(small, 32768, 1, dev)
    snaps = {}
    t = clock(dev)
    fresh = fit(
        x[:small],
        y[:small],
        val,
        truth,
        1,
        schedule=(order, signature),
        snapshots=snaps,
        fixed_only=True,
    )
    step_time = (clock(dev) - t) / signature["updates"]
    t = clock(dev)
    preds, _, _ = fixed_predictions(
        fresh, snaps, x, y, val[:1100], truth[:1100], val[1100:], truth[1100:], test
    )
    full_read = clock(dev) - t
    if not all(torch.isfinite(v).all() for vv in preds.values() for v in vv):
        raise ValueError("matched forecast pilot")
    cost = seconds * original / trained[-1]["curve"][-1]["updates"]
    cost += step_time * extra + full_read * len(budget.POOLS) * len(H) * (
        13 + 6 * (len(CFG["arms"]) - 1)
    )
    cost += (
        queries
        * search
        * math.ceil((len(val) + len(test)) / 1024)
        * sum(max(0.15, s[str(h)][0] / n) for s in sizes.values() for h in H)
    )
    return dict(
        parity=legacy,
        queries=1024,
        max_rows=n,
        search_sec=search,
        supervised_sec=seconds,
        projected_minutes=cost / 60,
        peak=torch.cuda.max_memory_reserved(dev) / GIB,
        matched_seconds_per_step=step_time,
        full_library_read_sec=full_read,
        original_paired_updates=original,
        extra_paired_updates=extra,
        paired_updates=original + extra,
    )


def encoding(net, zero, panel, dev):
    samples = []
    n = CFG["panel_batch"]
    for i in range(8):
        t = clock(dev)
        q = panel.arrays(panel.bank.rows[i * n : (i + 1) * n])[0]
        encode_batch(net, q)
        encode_batch(zero, q)
        samples.append((clock(dev) - t) / n)
    return sorted(samples[1:])[-1]


def amend(timing, pilots, stress):
    n = DESIGN["expected"]["sizes"]["large"]["n"]
    minutes = n * sum(p["paired_encoding_sec"] for p in pilots.values()) / 60
    timing.update(
        curve_capacity=stress, extra_windows_per_arm=n, bank_forward_minutes=minutes
    )
    timing["measured_peak_gib"] = max(timing["measured_peak_gib"], stress["peak"])
    timing["guarded_minutes"] += 1.35 * (minutes + stress["projected_minutes"]) + 20
