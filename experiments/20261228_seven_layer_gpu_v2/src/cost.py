"""Time an unrelated head and stress the real maximum library before issuing a plan."""

import math
import torch
from .runtime import clock, GIB
from .ladder import DESIGN
from .identity import CFG
from .horizon import H
from .inference import encode_batch
from .readers import neighbors, fit, predict, standardize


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
    # 13 real or permuted sources for A plus 6 each for the other two.
    # Nearest-neighbour votes for shuffled labels share the same similarity matrix.
    fits = 13 + 6 * (len(CFG["arms"]) - 1)
    queries = 11 + 4 * (len(CFG["arms"]) - 1)
    updates = (
        sum(
            math.ceil(s[str(h)][0] / DESIGN["batch"]) for s in sizes.values() for h in H
        )
        * DESIGN["marks"][-1]
    )
    cost = seconds * fits * updates / trained[-1]["curve"][-1]["updates"]
    cost += (
        queries
        * search
        * math.ceil((len(val) + len(test)) / 1024)
        * sum(max(0.15, s[str(h)][0] / n) for s in sizes.values() for h in H)
    )
    return dict(
        queries=1024,
        max_rows=n,
        search_sec=search,
        supervised_sec=seconds,
        projected_minutes=cost / 60,
        peak=torch.cuda.max_memory_reserved(dev) / GIB,
        paired_updates=fits * updates,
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
