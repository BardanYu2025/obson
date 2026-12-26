"""No development network scores or target fitting. Discard synthetic probe pilots."""

import numpy as np
import torch

from .identity import CFG, ROOT, read
from .inference import encode_batch, read_batch
from .location import effects
from .probes import ADDR, KINDS, WIDTH, fit, predict
from .runtime import GIB, clock


def pilot(net, zero, data, device, tick_ids):
    torch.cuda.reset_peak_memory_stats(device)
    rows = data.full["train", 1]
    n = CFG["panel_batch"]
    q, t = data.arrays(rows[: n * 7])
    full = []
    enc = []
    for i in range(7):
        x = q[i * n : i * n + n]
        t0 = clock(device)
        read_batch(net, x)
        t1 = clock(device)
        encode_batch(zero, x)
        t2 = clock(device)
        if i:
            full.append((t1 - t0) / n)
            enc.append((t2 - t1) / n)
    q, t = data.arrays([rows[i] for i in tick_ids])
    ids = np.flatnonzero(t > 0)
    m = CFG["trace_batch"]
    assert len(ids) >= m
    ids = ids[:m]
    t0 = clock(device)
    for f in (0, 1, 2, 3):
        effects(net, q[ids], t[ids], 75, f)
    trace = (clock(device) - t0) / (4 * m)
    return dict(
        read90=float(np.quantile(full, 0.90)),
        initial90=float(np.quantile(enc, 0.90)),
        trace=trace,
        peak=float(torch.cuda.max_memory_reserved(device) / GIB),
    )


def probe_pilot(device):
    rng = np.random.default_rng(79)
    x = rng.standard_normal((1024, WIDTH)).astype("f4")
    y = rng.choice([-1.0, 1.0], size=(1024, 3))
    addr = np.zeros((len(y), ADDR), dtype="f4")
    times = {}
    for kind in KINDS:
        fit(kind, 71, device, x, y, np.ones_like(y), addr, epochs=1)
        t0 = clock(device)
        model = fit(kind, 71, device, x, y, np.ones_like(y), addr, epochs=3)
        times[kind] = (clock(device) - t0) / 24
        predict(model, x, addr)
    return times


def estimate(stats, pilots, costs):
    from .location import POSITIONS

    counts = read(ROOT / "configs/order-support.json")
    real = 3 + sum(
        stats[str(k)][name] for name in ["train", "dev"] for k in CFG["periods"]
    )
    shift = sum(
        2 * stats[str(k)][s + "_shift"]
        for s in ("train", "development")
        for k in CFG["periods"]
    )
    trace = 2 * len(CFG["periods"]) * len(POSITIONS) * 4 * CFG["intervention_windows"]
    order = sum(t["native"] + 4 * t["conditional"]["n"] for t in counts.values())

    def batches(n):
        return (n + CFG["batch"] - 1) // CFG["batch"]

    cal = counts["calibration"]
    probe_steps = (
        (5 * batches(cal["native"]) + 6 * batches(4 * cal["conditional"]["n"]))
        * CFG["epochs"]
        * len(CFG["probe_seeds"])
    )
    by_arm = {}
    for arm, p in pilots.items():
        by_arm[arm] = dict(
            price=(real + shift) * p["read90"],
            position=trace * p["trace"],
            order=order * (p["read90"] + p["initial90"]),
            probes=sum(costs.values()) * probe_steps,
        )
    seconds = sum(sum(x.values()) for x in by_arm.values())
    return dict(
        arm_seconds=by_arm,
        compute_minutes=seconds / 60,
        guarded_minutes=seconds * 1.35 / 60 + 12,
        peak_gib=max(p["peak"] for p in pilots.values()),
        forward_counts=[real, shift, trace, order],
    )
