"""One device-only preflight chooses a common microbatch by time and memory headroom."""

from dataclasses import replace
import gc
import time

import numpy as np
import torch

from .common import CAPS, QUOTAS
from .objective import batch_losses, optimizer, update
from .views import sample


def memory_sample(corpus, stats):
    rng = np.random.default_rng(120216)
    for _ in range(32):
        sid, row = corpus.draw(0, 0, rng)
        view = sample(corpus.shard(sid), row, stats)
        if len(view.x) == sum(CAPS):
            return view
    # For a short scoped source, pad the encoder exactly as a mixed-length batch would.
    # Decoder addresses and targets still refer to the original observed bars.
    pad = sum(CAPS) - len(view.x)

    def extend(a):
        return np.pad(a, [(0, pad), *[(0, 0)] * (a.ndim - 1)])

    return replace(
        view,
        **{
            k: extend(getattr(view, k))
            for k in ("x", "context", "geom", "period", "valid")
        },
    )


def trial(arm, size, corpus, stats, device, factory, config, stress):
    model = factory(arm, stats, 42, device)
    opt = optimizer(model)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds = []
    for i in range(1 + config["timed_updates"]):
        start = time.perf_counter()
        update(model, opt, corpus, stats, 42, i + 1, 1000, microbatch=size)
        torch.cuda.synchronize()
        if i:
            seconds.append(time.perf_counter() - start)
    steady_peak = torch.cuda.max_memory_allocated()
    opt.zero_grad(set_to_none=True)
    rngs = [np.random.default_rng([120217, i]) for i in range(size)]
    terms = batch_losses(model, [stress] * size, [0] * size, rngs, [0] * size)
    torch.stack([value for value, _ in terms]).mean().backward()
    torch.cuda.synchronize()
    return {
        "seconds": seconds,
        "median_update_seconds": float(np.median(seconds)),
        "endpoints_per_second": sum(QUOTAS) / float(np.median(seconds)),
        "regular_peak_allocated_bytes": steady_peak,
        "max_shape_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "max_shape_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def choose(trials, near_fastest_ratio):
    candidates = []
    for record in trials:
        arms = record["arms"]
        if record["eligible"] and all(k in arms for k in ("P2", "P3")):
            times = [arms[k]["median_update_seconds"] for k in ("P2", "P3")]
            if all(np.isfinite(t) and t > 0 for t in times):
                candidates.append((record["size"], sum(times)))
    if not candidates:
        raise RuntimeError(
            "No common microbatch fits both arms inside the signed device memory budget"
        )
    fastest = min(t for _, t in candidates)
    return min(size for size, t in candidates if t <= near_fastest_ratio * fastest)


def benchmark(corpus, stats, device, factory, config):
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    limit = int(free * config["memory_fraction"])
    stress = memory_sample(corpus, stats)
    trials = []
    for size in config["candidates"]:
        record = {"size": size, "eligible": True, "arms": {}}
        for arm in ("P2", "P3"):
            try:
                reading = trial(
                    arm, size, corpus, stats, device, factory, config, stress
                )
                record["arms"][arm] = reading
                if reading["max_shape_peak_reserved_bytes"] > limit:
                    record.update(
                        eligible=False, reason="memory_headroom", limiting_arm=arm
                    )
            except torch.cuda.OutOfMemoryError:
                record.update(eligible=False, reason="cuda_oom", limiting_arm=arm)
            gc.collect()
            torch.cuda.empty_cache()
            if not record["eligible"]:
                break
        trials.append(record)
        print(f"GPU microbatch {size}: {record}", flush=True)
        if not record["eligible"]:
            break
    chosen = choose(trials, config["near_fastest_ratio"])
    return {
        "chosen": chosen,
        "trials": trials,
        "memory_budget_bytes": limit,
        "initial_free_bytes": free,
        "device_bytes": total,
        "max_market_slots_probed": len(stress.x),
    }
