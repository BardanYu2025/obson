"""Trial work is discarded. No development scores and no formal updates."""

import gc
import shutil
import torch
import numpy as np
from .batches import epoch, verify_schedule
from .identity import CFG, read, save, stamp, digest, check
from .runtime import GIB, clock
from .train import initialize, update, fingerprint, backward
from .inference import panel, Precision, read_batch
from .storage import snapshot, write, proof
from .readout import labels
from .metrics import measure


def verify(data):
    schedule = verify_schedule(data)
    for (s, k), rows in data.full.items():
        spec = data.train_bp[f"{s}_{k}"]
        if s == "train":
            continue
        q, _ = data.arrays(rows)
        cells, unique = labels(q)
        assert [int((cells == i).sum()) for i in range(4)] == [
            v["n"] for v in spec["first_256_cells"]
        ]
        assert int((cells < 0).sum()) == spec["same_bar"]
        if s == "calibration" and k == 1:
            blocks = np.array([r[3] for r in rows])
            for b in np.unique(blocks):
                assert all((cells[blocks != b] == i).any() for i in range(4))
    print(
        "Verified 16 training permutations, 648 legacy windows and 14,110 primary development windows. No development fits.",
        flush=True,
    )
    return schedule


def trial_rows(data):
    # All bucket widths; a complete full-window group for the memory sweep.
    rows = epoch(data, CFG["seeds"][0], 0)
    gather = np.concatenate(rows)
    full = gather[gather[:, 1] == 512][:32]
    examples = [
        gather[gather[:, 1] == n][0] for n in [1, 2, 5, 9, 17, 64, 65, 255, 511]
    ]
    return full, np.vstack([full[:28], examples])


def fragments(net, data, full, micro):
    backward(net, data, full, micro, True)
    return {
        k: torch.cat([p.grad.flatten() for p in g]) for k, g in net.groups().items()
    }


def capacity(data, dev, full):
    for b in CFG["micro_tokens"]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            net, _unused = initialize(CFG["seeds"][0], dev)
            g = fragments(net, data, full, b)
            peak = torch.cuda.max_memory_reserved(dev)
            ref = fragments(net, data, full, max(512, b // 2))
            delta = {
                k: float((v - ref[k]).norm() / ref[k].norm().clamp_min(1e-12))
                for k, v in g.items()
            }
            print(
                "Micro tokens",
                b,
                "peak GiB",
                round(peak / GIB, 2),
                "gradient relative discrepancies",
                delta,
                flush=True,
            )
            if (
                not np.isfinite(list(delta.values())).all()
                or max(delta.values()) > 0.002
            ):
                raise RuntimeError("microbatch equivalence failure")
            if peak < 0.9 * min(
                86 * GIB, 0.9 * torch.cuda.get_device_properties(dev).total_memory
            ):
                return b
        except torch.cuda.OutOfMemoryError:
            print("Reducing microbatch only", flush=True)
        finally:
            net = _unused = g = ref = None
    raise MemoryError("No certified microbatch")


@torch.no_grad()
def check_lengths(net, data, dev):
    q, _ = data.arrays(data.full["train", 1][:6])
    ns = np.array([1, 2, 17, 255, 511, 512])
    obs = Precision()
    both = read_batch(net, q, obs, ns)
    dirty = q.copy()
    for j, n in enumerate(ns):
        dirty[j, : 512 - n] = 13.13
    changed = read_batch(net, dirty, obs, ns)
    assert np.array_equal(both["state"], changed["state"])
    for j, n in enumerate(ns):
        one = read_batch(net, q[j : j + 1, -n:], obs)
        np.testing.assert_allclose(
            both["state"][j], one["state"][0], rtol=0.0002, atol=0.0003
        )
        diff = np.max(np.abs(1e4 * np.log(one["model"][0] / both["model"][j, -n:])))
        if diff > 0.01:
            raise ValueError(f"padding disagreement {diff} bp")
    if not obs.result()["passed"]:
        raise ValueError(obs.result())
    return obs.result()


def pilot(folder, data, dev, seed, budget, key, full, mixed):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    net, opt = initialize(seed, dev)
    init = fingerprint(net)
    immutable = fingerprint(net.fixed)
    lengths = check_lengths(net, data, dev)
    times = []
    order = epoch(data, seed, 0)
    timed = [order[j] for j in np.linspace(0, len(order) - 1, 8, dtype=int)]
    for i, rows in enumerate([full, mixed, *timed], 1):
        start = clock(dev)
        log = update(net, opt, data, rows, budget, i, i == 1)
        times.append(clock(dev) - start)
        if i == 1:
            assert log["loss"]["fixed"] == log["loss"]["learned"]
            assert fingerprint(net.head["fixed"]) == fingerprint(net.head["learned"])
            assert immutable == fingerprint(net.fixed) != fingerprint(net.change)
            print("Identical first heads, isolated gradients", log, flush=True)
    # A short-heavy update has many more states than a 32-window update.
    heavy = max(order, key=len)
    peak_start = clock(dev)
    backward(net, data, heavy, budget, True)
    heavy_seconds = clock(dev) - peak_start
    net.zero_grad(set_to_none=True)
    tick = clock(dev)
    ck = folder / f"pilot-{seed}.pt"
    write(ck, snapshot(net, opt, seed, key, len(times), []))
    save_seconds = clock(dev) - tick
    proof(net, opt, ck, data, dev, seed, budget, mixed)
    replay = clock(dev) - tick
    obs = Precision()
    q, t = data.arrays(data.full["train", 1][:128])
    tick = clock(dev)
    out = panel(net, q, obs, True)
    read_seconds = (clock(dev) - tick) / len(q)
    tick = clock(dev)
    measure(q, out["model"], np.full(len(q), 512), t, True)
    metric_seconds = (clock(dev) - tick) / len(q)
    if not obs.result()["passed"]:
        raise RuntimeError(obs.result())
    result = dict(
        init=init,
        step_p90=float(np.quantile(times[2:], 0.90)),
        peak_gib=torch.cuda.max_memory_reserved(dev) / GIB,
        timing_seconds=times[2:],
        lengths=lengths,
        short_stress_seconds=heavy_seconds,
        short_samples=len(heavy),
        post=obs.result(),
        restore_seconds=replay,
        save_seconds=save_seconds,
        read=read_seconds,
        measure=metric_seconds,
    )
    print("Seed", seed, "pilot", result, flush=True)
    return result


def preflight(work, data, dev, ident, orders):
    if shutil.disk_usage(work).free < 10 * GIB:
        raise OSError("Need 10 GiB after input preparation")
    full, mixed = trial_rows(data)
    budget = capacity(data, dev, full)
    pilots = {}
    for s in CFG["seeds"]:
        pilots[str(s)] = pilot(
            work / "trial" / str(s), data, dev, s, budget, digest(ident), full, mixed
        )

    def worst(k):
        return max(r[k] for r in pilots.values())

    train = 2 * CFG["steps"] * worst("step_p90")
    # Includes paired wick replays (9 views), controls, monitor snapshots, context and rolling traces.
    score = 2 * (1200000 * worst("read") + 100000 * worst("measure") + 420)
    other = 2 * (85 * worst("save_seconds") + worst("restore_seconds") + 120)
    plan = dict(
        ident=ident,
        orders=orders,
        budget=budget,
        pilots=pilots,
        seeds=CFG["seeds"],
        steps=CFG["steps"],
        update_hours=train / 3600,
        assessment_hours=score / 3600,
        guarded_hours=1.3 * (train + score + other) / 3600,
    )
    save(work / "plan.json", plan)
    save(work / "plan-receipt.json", stamp(work / "plan.json"))
    display(plan)


def display(p):
    print(
        f"Preflight passed. 2 seeds x {p['steps']} updates, micro tokens {p['budget']}. Updates {p['update_hours']:.2f} h, scoring estimate {p['assessment_hours']:.2f} h, guarded total {p['guarded_hours']:.2f} h. No time cutoff.",
        flush=True,
    )


def approved(work, ident, orders):
    check(work / "plan.json", read(work / "plan-receipt.json"))
    p = read(work / "plan.json")
    assert (
        p["ident"] == ident
        and p["orders"] == orders
        and p["steps"] == CFG["steps"]
        and p["seeds"] == CFG["seeds"]
    )
    assert p["budget"] in CFG["micro_tokens"]
    return p
