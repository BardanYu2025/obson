"""Disposable pilots. No model sees development prices here."""

import gc
import shutil
import numpy as np
import torch
from .identity import ROOT, CFG, read, save, check, stamp, digest
from .batches import verify_schedule, epoch
from .runtime import GIB, clock
from .questions import coverage
from .model import path
from .inference import read_batch, panel, matrices, array
from .metrics import measure
from .storage import write, proof, snapshot
from .train import (
    initialize,
    addresses,
    align,
    certify,
    apply_start,
    backward,
    update,
)
from .price import monitor_data, positions


def verify(data):
    code = verify_schedule(data)
    assert coverage(data) == read(ROOT / "configs/order-support.json")
    assert (
        sum(r["steps"] for r in read(ROOT / "configs/coverage.json")["epochs"])
        == CFG["steps"]
    )
    assert len(CFG["arms"]) * len(CFG["seeds"]) * CFG["steps"] == CFG["step_target"]
    _, _, starts = monitor_data(data)
    for seed in CFG["seeds"]:
        a = addresses(data, seed)
        assert len(set(a[:, 0])) == len(a)
        assert all(not (j <= u + 512 and j + 511 >= u) for u in starts for j in a[:, 0])
    assert min(np.bincount(positions(n, 648)[1]).min() for n in CFG["lengths"]) >= 12
    print(
        "Verified 16 permutations, 648 fixed windows, 14110 primary windows, 6005 matched order questions. No development scores.",
        flush=True,
    )
    return code


def oracle(s):
    n = s.size(-1)
    result = torch.zeros_like(s)
    for i in range(n):
        for j in range(n):
            k = list(range(min(i, j) + 1, max(i, j)))
            if k:
                w = torch.softmax(s[..., i, k], -1)
                result[..., i, j] = (
                    w
                    * (s[..., i, k] + s[..., k, j] - s[..., k, k] - s[..., i, j, None])
                ).sum(-1)
    return result


def path_check(dev):
    torch.manual_seed(234)
    i = torch.arange(9, device=dev)
    d = i[None, :] - i[:, None]
    mask = torch.stack([d > 0, d > 1])
    for scale in (1.0, 8.0):
        s = (torch.randn(2, 2, 9, 9, device=dev) * scale).requires_grad_()
        a = path(s, mask)
        x = s.detach().double().requires_grad_()
        b = oracle(x)
        w = torch.randn_like(a)
        g = torch.autograd.grad((a * w).sum(), s)[0]
        ref = torch.autograd.grad((b * w).sum(), x)[0]
        torch.testing.assert_close(a.double(), b, atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(g.double(), ref, atol=1e-4, rtol=1e-4)
    assert torch.equal(a.diagonal(dim1=-2, dim2=-1), torch.zeros_like(a[..., 0]))
    s = torch.zeros(1, 1, 512, 512, device=dev)
    j = torch.arange(512, device=dev)
    dist = j[None, :] - j[:, None]
    mask = torch.stack([dist > 0, dist > 1])
    s[0, 0, 0, 511] = 60.0
    assert torch.isfinite(path(s, mask)).all()
    from .model import legacy_directed

    s[0, 0, 0, 511] = 120.0
    assert not torch.isfinite(legacy_directed(s, mask)).all()
    s[0, 0, 0, 420] = 237.0
    s[0, 0, 0, 195] = 110.0
    s[0, 0, 1, 2] = 8.0
    s.requires_grad_()
    y = path(s, mask)
    assert y[0, 0, 0, 2] == 8 and torch.isfinite(y).all()
    assert torch.isfinite(torch.autograd.grad(y.sum(), s)[0]).all()
    m = mask[:, :9, :9]
    for scale in (32.0, 88.0, 104.0, 300.0):
        t = torch.randn(2, 2, 9, 9, device=dev) * scale
        t[0, 0, 0, 1] = -scale
        t[0, 0, 0, 6] = 2 * scale
        t.requires_grad_()
        x = t.detach().double().requires_grad_()
        a, b = path(t, m), oracle(x)
        w = torch.randn_like(a)
        g = torch.autograd.grad((a * w).sum(), t)[0]
        ref = torch.autograd.grad((b * w).sum(), x)[0]
        torch.testing.assert_close(a.double(), b, atol=0.001, rtol=2e-5)
        torch.testing.assert_close(g.double(), ref, atol=0.003, rtol=0.0002)


def trial_rows(data, seed):
    order = epoch(data, seed, 0)
    a = np.concatenate(order)
    full = a[a[:, 1] == 512][:32]
    sample = [a[a[:, 1] == n][0] for n in [1, 2, 5, 9, 17, 64, 65, 255, 511]]
    return order, full, np.vstack([full[:4], sample])


def fragments(net, data, rows, micro):
    val = backward(net, data, rows, micro)
    assert torch.isfinite(val).all()
    return [torch.cat([p.grad.flatten() for p in g]) for g in net.groups()]


def equivalence(net, data, rows, budget):
    a = fragments(net, data, rows, budget)
    b = fragments(net, data, rows, max(512, budget // 2))
    err = [float((v - w).norm() / w.norm().clamp_min(1e-12)) for v, w in zip(a, b)]
    if not np.isfinite(err).all() or max(err) > 0.002:
        raise RuntimeError(f"Microbatch disagreement {err}")
    return err


def capacity(data, dev):
    _, rows, _ = trial_rows(data, CFG["seeds"][0])
    for m in CFG["micro_tokens"]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            net, opt = initialize(CFG["seeds"][0], dev)
            update(net, opt, data, rows, m, 1, True)
            update(net, opt, data, rows, m, 2)
            peak = torch.cuda.max_memory_reserved(dev) / GIB
            print("Micro", m, "full-step reserved GiB", round(peak, 2), flush=True)
            if peak < 0.85 * min(
                86, 0.9 * torch.cuda.get_device_properties(dev).total_memory / GIB
            ):
                return m
        except torch.cuda.OutOfMemoryError:
            print("Reducing common micro only", flush=True)
        finally:
            net = opt = None
    raise MemoryError("No safe common microbatch")


@torch.no_grad()
def check_lengths(net, q):
    ns = np.array([1, 2, 17, 255, 511, 512])
    x = q[: len(ns)].copy()
    x[0] = 100.0
    x[1] = 100.0
    x[1, -1, 1] = 110.0
    both = read_batch(net, x, ns)
    # Compare to recovery before transferring the FP32 state to host memory.
    dev = next(net.parameters()).device
    z = net.record(
        torch.from_numpy(x).to(dev), torch.from_numpy(ns).to(dev), matrices(net)
    )
    direct = array(net.recover(z, matrices(net)))
    saved = both["state"]
    delta = np.linalg.norm(array(z)[:, 3:] - saved[:, 3:], axis=1) / np.maximum(
        1e-15, np.linalg.norm(saved[:, 3:], axis=1)
    )
    error = np.nanmax(abs(1e4 * np.log(direct / both["model"])))
    assert (
        np.array_equal(saved, array(z))
        and delta.max() < CFG["fp32_relative"]
        and error < CFG["drift_bp"]
    )
    dirty = x.copy()
    for j, n in enumerate(ns):
        dirty[j, : 512 - n] = np.nan
    other = read_batch(net, dirty, ns)
    assert np.array_equal(both["state"], other["state"])
    drift = []
    for j, n in enumerate(ns):
        v = read_batch(net, x[j : j + 1, -n:])
        np.testing.assert_allclose(
            both["state"][j], v["state"][0], atol=0.001, rtol=2e-4
        )
        drift.append(
            float(np.max(np.abs(1e4 * np.log(v["model"][0] / both["model"][j, -n:]))))
        )
    if max(drift) > 0.01:
        raise ValueError(f"padding discrepancy {drift}")
    t, folds, vs = matrices(net)
    for a in [t, *folds]:
        assert float((a.T @ a - torch.eye(512, device=t.device)).abs().max()) < 2e-5
    assert all(abs(float(v.norm()) - 1.0) < 1e-5 for v in vs)
    return dict(padding_bp=drift, relative=float(delta.max()), storage_bp=float(error))


def pilot(folder, data, dev, seed, arm, mats, initial, budget, key):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    net, opt = initialize(seed, dev)
    assert apply_start(net, opt, arm, mats) == initial
    order, full, mixed = trial_rows(data, seed)
    q, t = data.arrays(data.full["train", 1][:64])
    lengths = check_lengths(net, q)
    discrepancy = equivalence(net, data, full, budget)
    before = read_batch(net, q[:4])["model"]
    samples = [order[j] for j in np.linspace(0, len(order) - 1, 8, dtype=int)]
    times, logs = [], []
    for i, rows in enumerate([full, mixed, *samples], 1):
        t0 = clock(dev)
        logs.append(update(net, opt, data, rows, budget, i, i == 1))
        times.append(clock(dev) - t0)
        if i == 1:
            change = float(
                np.mean(abs(1e4 * np.log(read_batch(net, q[:4])["model"] / before)))
            )
            if not np.isfinite(change) or change <= 0:
                raise RuntimeError("missing price update")
    heavy = max(order, key=len)
    t0 = clock(dev)
    print(seed, arm, "short-window stress", len(heavy), flush=True)
    val = backward(net, data, heavy, budget)
    for g in net.groups():
        torch.nn.utils.clip_grad_norm_(g, 1.0, error_if_nonfinite=True)
    assert torch.isfinite(val).all()
    short = clock(dev) - t0
    net.zero_grad(set_to_none=True)
    path0 = folder / "pilot.pt"
    t0 = clock(dev)
    write(path0, snapshot(net, opt, seed, key, len(times), logs))
    save_time = clock(dev) - t0
    proof(net, opt, path0, data, dev, seed, budget, mixed)
    replay = clock(dev) - t0
    t0 = clock(dev)
    out = panel(net, q)
    seconds = (clock(dev) - t0) / len(q)
    t0 = clock(dev)
    measure(q, out["model"], np.full(len(q), 512), t, True)
    metric = (clock(dev) - t0) / len(q)
    p90 = float(np.quantile(times[2:], 0.9))
    peak = torch.cuda.max_memory_reserved(dev) / GIB
    print(
        seed,
        arm,
        "gradient error",
        discrepancy,
        "first norms/clip/displacement",
        logs[0]["gradient"],
        logs[0]["clip"],
        logs[0]["delta"],
        "p90",
        round(p90, 3),
        "peak GiB",
        round(peak, 2),
        flush=True,
    )
    return dict(
        init=initial,
        post_check=check_lengths(net, q),
        padding=lengths,
        micro_difference=discrepancy,
        first=logs[0],
        change_bp=change,
        step_p90=p90,
        peak_gib=peak,
        timing=times,
        short_seconds=short,
        short_count=len(heavy),
        save_seconds=save_time,
        restore_seconds=replay,
        read=seconds,
        measure=metric,
    )


def preflight(work, data, dev, ident, orders):
    free = shutil.disk_usage(work).free / GIB
    if free < CFG["min_disk_gib"]:
        raise OSError(f"Need 18 GiB after inputs, available {free:.2f}")
    print(
        f"After input verification {free:.2f} GiB free. Testing path, microbatch and both starts",
        flush=True,
    )
    from .incident import incident

    path_check(dev)
    evidence = incident(work, data, dev, ident, orders)
    gc.collect()
    torch.cuda.empty_cache()
    budget = capacity(data, dev)
    starts, pilots = {}, {}
    for seed in CFG["seeds"]:
        net, _ = initialize(seed, dev)
        rows = addresses(data, seed)
        t0 = clock(dev)
        mats, energy = align(net, data, rows)
        dt = clock(dev) - t0
        del net, _
        record = certify(seed, dev, mats)
        mark = write(work / f"start-{seed}.pt", mats)
        starts[str(seed)] = dict(
            **record,
            trace=energy,
            align_seconds=dt,
            addresses=rows.tolist(),
            stamp=mark,
        )
        print(
            "Certified pair",
            seed,
            "shared",
            record["shared"],
            "aligned",
            dt,
            "seconds",
            flush=True,
        )
        for arm in CFG["arms"]:
            pilots[f"{seed}-{arm}"] = pilot(
                work / "trial" / f"{seed}-{arm}",
                data,
                dev,
                seed,
                arm,
                mats,
                record["init"][arm],
                budget,
                digest(ident),
            )

    def worst(key):
        return max(p[key] for p in pilots.values())

    # Each nominal step is priced as a full step. Additionally charge every
    # short window as part of the measured short-heavy batch, rounded up by epoch.
    extra = {}
    for seed in CFG["seeds"]:
        n = pilots[f"{seed}-A"]["short_count"] - 1
        extra[str(seed)] = sum(
            (sum(int((x[:, 1] < 512).sum()) for x in epoch(data, seed, i)) + n - 1) // n
            for i in range(CFG["epochs"])
        )
    train = CFG["step_target"] * worst("step_p90") + 2 * sum(extra.values()) * worst(
        "short_seconds"
    )
    score = 4 * (1150000 * worst("read") + 140000 * worst("measure") + 480)
    extras = 4 * (90 * worst("save_seconds") + worst("restore_seconds") + 150)
    plan = dict(
        ident=ident,
        incident=evidence,
        orders=orders,
        budget=budget,
        pilots=pilots,
        starts=starts,
        seeds=CFG["seeds"],
        arms=CFG["arms"],
        steps=CFG["steps"],
        initial_free_gib=free,
        extra_short_batches=extra,
        update_hours=train / 3600,
        assessment_hours=score / 3600,
        guarded_hours=1.3 * (train + score + extras) / 3600,
    )
    save(work / "plan.json", plan)
    save(work / "plan-receipt.json", stamp(work / "plan.json"))
    display(plan)


def display(p):
    print(
        f"Preflight passed. 2 seeds x 2 starts x {p['steps']} steps, micro tokens {p['budget']}. Updates {p['update_hours']:.2f} h, scoring estimate {p['assessment_hours']:.2f} h, guarded total {p['guarded_hours']:.2f} h. No time cutoff.",
        flush=True,
    )


def approved(work, ident, orders):
    check(work / "plan.json", read(work / "plan-receipt.json"))
    p = read(work / "plan.json")
    check(work / "incident.json", p["incident"])
    assert read(work / "incident.json")["passed"] is True
    assert (
        p["ident"] == ident
        and p["orders"] == orders
        and p["budget"] in CFG["micro_tokens"]
    )
    for k in ("seeds", "arms", "steps"):
        assert p[k] == CFG[k]
    for seed in CFG["seeds"]:
        check(work / f"start-{seed}.pt", p["starts"][str(seed)]["stamp"])
    return p
