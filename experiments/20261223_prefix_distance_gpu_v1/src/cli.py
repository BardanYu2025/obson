"""Operator-controlled paired GPU diagnosis. Preflight and run are disjoint."""

import fcntl
import gc
import hashlib
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .comparison import contrast, conclude
from .data import N, prepare_data, quotes, raw, schedule, signature
from .delivery import deliver, interrupted, pack, unpack
from .evaluate import evaluate, monitor
from .identity import CFG, ROOT, check, digest, read, save, stamp
from .net import factors
from .runtime import GIB, clock, setup
from .train import (
    advance,
    architecture,
    batch,
    calibration,
    gradients,
    persist,
    resume,
    start,
)


def stats(q):
    o, h, low, c = np.moveaxis(np.log(q), -1, 0)
    return [
        float(np.median(v) * 1e4)
        for v in (h - np.maximum(o, c), np.minimum(o, c) - low)
    ]


def require_space(work, gib):
    free = shutil.disk_usage(work).free / GIB
    print(f"{work}: {free:.1f} GiB available", flush=True)
    if free < gib:
        raise OSError(f"Require {gib} GiB free")


def milestones(steps):
    return sorted(
        {(steps * i + 7) // 8 for i in range(1, 9)} | {min(steps, CFG["old_step"])}
    )


def mark(t, steps):
    return t == 1 or t in milestones(steps)


def fingerprint(net):
    h = hashlib.sha256()
    for name, v in net.state_dict().items():
        h.update(name.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def choose(secs, overhead):
    # Exact exposure. Speed only affects estimated duration.
    steps, r = divmod(CFG["windows"] * CFG["epochs"], CFG["batch"])
    if r or not np.isfinite([secs, overhead]).all() or secs <= 0 or overhead < 0:
        raise ValueError("invalid estimate")
    forecast = len(CFG["arms"]) * len(CFG["seeds"]) * steps * secs
    guarded = 1.35 * (forecast + overhead) + 600
    print(
        f"4 runs x {steps}: updates {forecast / 3600:.2f}h, other {overhead / 3600:.2f}h, guarded {guarded / 3600:.2f}h. No deadline.",
        flush=True,
    )
    return steps, guarded


def smoke(net, x, unit, chunk, device, arm):
    # Isolated prefix must agree with that row when a longer sequence is processed.
    with torch.no_grad():
        f, _, a = factors(x[:1], unit)
        k = N // 2
        u = net.encoder(f[:, :k], a, k - 1)
        v = net.encoder(f[:, : k + 1], a, k - 1)[:, :1]
        torch.testing.assert_close(u, v, rtol=2e-4, atol=float(a.max()) * 2e-6)
        v = net.encoder(f, a, N - 1)[:, 0]
        out = net.decoder(v, True)
        single = net.decoder(v)
        if not torch.equal(single[1], out[1]):
            raise ValueError("length path")
        torch.testing.assert_close(out[2], single[2], atol=1e-4, rtol=2e-4)

    # Same objective before/after repartition on the largest sequence.
    def calc(c):
        costs, _ = gradients(net, x[:1], unit, c, 1.0, arm=arm)
        return np.array(costs), torch.cat([p.grad.flatten() for p in net.parameters()])

    losses, g = calc(chunk)
    k, h = calc(max(1, chunk // 2))
    diff = float((g - h).norm() / h.norm().clamp_min(1e-15))
    if not (np.allclose(losses, k, atol=2e-5, rtol=2e-5) and diff <= 0.002):
        raise ValueError(f"Prefix split discrepancy {losses} {k} {diff}")
    return diff


def pilot(folder, plan, bars, train, order, seed, dev):
    net, opt = start(seed, dev)
    unit = plan["unit"]
    chunk = plan["chunk"]
    x = batch(bars, train, order, 1, dev)
    arm = plan["arm"]
    initial = fingerprint(net)
    delta = smoke(net, x, unit, chunk, dev, arm)
    timings = []
    for step in range(1, 7):
        begin = clock(dev)
        r = advance(
            net,
            opt,
            batch(bars, train, order, step, dev),
            unit,
            chunk,
            plan["beta"],
            step,
            plan["steps"],
            step == 1,
            arm,
        )
        duration = clock(dev) - begin
        if step == 1:
            audit = r["audit"]
        elif step >= 3:
            timings.append(duration)
    persist(folder, net, opt, 6, plan, seed, [])
    # Resume fixture from the true next minibatch. Verify the uninterrupted step too.
    nxt = batch(bars, train, order, 7, dev)
    advance(net, opt, nxt, unit, chunk, plan["beta"], 7, plan["steps"], arm=arm)
    recovered, other, count, _ = resume(folder, plan, seed, dev)
    advance(
        recovered,
        other,
        nxt,
        unit,
        chunk,
        plan["beta"],
        count + 1,
        plan["steps"],
        arm=arm,
    )
    torch.testing.assert_close(
        net.state_dict(), recovered.state_dict(), rtol=1e-5, atol=1e-7
    )
    torch.testing.assert_close(
        opt.state_dict(), other.state_dict(), rtol=1e-5, atol=1e-7
    )
    peak = torch.cuda.max_memory_reserved(dev) / GIB
    begin = clock(dev)
    deliver(folder, folder / "pilot.tar.gz", plan, nxt, True, dev, {})
    replay = clock(dev) - begin
    speed = float(np.quantile(timings, 0.9))
    print(
        f"Pilot {arm} {seed}: full update p90={speed:.3f}s, peak reserved={peak:.2f} GiB, clean export {replay:.1f}s",
        flush=True,
    )
    return dict(
        seed=seed,
        arm=arm,
        initial=initial,
        p90=speed,
        timings=timings,
        audit=audit,
        split_error=delta,
        peak=peak,
        replay=replay,
    )


def select_pilot(bars, train, info):
    rows = []
    for j in range(0, len(train), 512):
        sample = train[j : j + 512]
        _, v = quotes(bars, sample, info)
        rows.extend([r for r, k in zip(sample, v) if k > 0])
        if len(rows) >= 16:
            return rows[:16]
    raise RuntimeError("No training fixtures for one-tick checks")


def attempt(work, basic, bars, train, devrows, orders, info, device, chunk):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    unit = basic["unit"]
    print("Testing prefix chunk", chunk, flush=True)
    beta, cal = calibration(bars, train, orders, unit, device, chunk)
    print(f"Shared length coefficient beta={beta:.7g}", flush=True)
    check_net, _ = start(CFG["seeds"][0], device)
    counts = {
        k: sum(p.numel() for p in part.parameters())
        for k, part in [("encoder", check_net.encoder), ("decoder", check_net.decoder)]
    }
    if counts != dict(encoder=862464, decoder=676487):
        raise ArithmeticError("Model budget drift")
    print("Parameters", counts, flush=True)
    del check_net
    plan = dict(
        basic,
        parameters=counts,
        beta=beta,
        gradient_calibration=cal,
        chunk=chunk,
        steps=len(orders[CFG["seeds"][0]]),
    )
    root = work / "pilots" / f"{time.time_ns()}-{chunk}"
    pilots = [
        pilot(
            root / f"{arm}-{s}", dict(plan, arm=arm), bars, train, orders[s], s, device
        )
        for s in CFG["seeds"]
        for arm in CFG["arms"]
    ]
    initial = {}
    for s in CFG["seeds"]:
        hashes = {p["initial"] for p in pilots if p["seed"] == s}
        if len(hashes) != 1:
            raise ValueError("not paired initializations")
        initial[str(s)] = hashes.pop()
    if len(set(initial.values())) != len(CFG["seeds"]):
        raise ValueError("duplicated seeds")
    rows = select_pilot(bars, train, info)
    q, tick = quotes(bars, rows, info)
    if len(q) != 16 or (tick <= 0).any():
        raise ValueError("Timing sample lacks tick support")
    m, _ = start(CFG["seeds"][0], device)
    timing = clock(device)
    monitor(m, q, tick, unit, device)
    mon = clock(device) - timing
    timing = clock(device)
    evaluate(
        m, m, q, tick, rows, unit, plan["typical"], device, basic["stats"]["support"]
    )
    devtime = clock(device) - timing
    # Upper estimate: every held development mother gets the one-tick probes.
    overhead = len(pilots) * (
        devtime * np.ceil(len(devrows) / len(rows))
        + mon * 48
        + max(r["replay"] for r in pilots)
        + 300
    )
    cap = basic["source"]["cap"] / GIB
    peak = torch.cuda.max_memory_reserved(device) / GIB
    if peak > 0.94 * cap:
        raise torch.cuda.OutOfMemoryError("under 6% safety headroom")
    steps, guard = choose(max(r["p90"] for r in pilots), overhead)
    plan.update(
        steps=steps,
        initial=initial,
        estimate_seconds=guard,
        overhead_seconds=float(overhead),
        expected_update_seconds=float(
            np.median([np.median(r["timings"]) for r in pilots])
        ),
        total_updates=steps * len(pilots),
        pilots=pilots,
        peak_gib=peak,
        pilot_eval_seconds=devtime,
    )
    return plan


def plan_read(work):
    check(work / "plan.json", read(work / "plan-receipt.json"))
    return read(work / "plan.json")


def trial_size(x, unit, chunk, device):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    net, opt = start(CFG["seeds"][0], device)
    times = []
    for t in range(1, 5):
        begin = clock(device)
        advance(
            net,
            opt,
            x,
            unit,
            chunk,
            1.0,
            t,
            CFG["windows"],
            audit=t == 1,
            arm="distance",
        )
        if t > 1:
            times.append(clock(device) - begin)
    return dict(
        chunk=chunk,
        median=float(np.median(times)),
        seconds=times,
        peak=torch.cuda.max_memory_reserved(device) / GIB,
    )


def tune(basic, bars, train, orders, device):
    # Never select by price performance. Measurements discarded, both arms restart.
    s = CFG["seeds"][0]
    x = batch(bars, train, orders[s], 1, device)
    safe = []
    trials = []
    for c in CFG["timing_candidates"]:
        try:
            rec = trial_size(x, basic["unit"], c, device)
        except torch.cuda.OutOfMemoryError:
            trials.append(dict(chunk=c, oom=True))
            print("Timing OOM", c, flush=True)
            break
        print("Throughput trial", rec, flush=True)
        trials.append(rec)
        if rec["peak"] > 0.94 * basic["source"]["cap"] / GIB:
            break
        safe.append(rec)
    ranked = [x["chunk"] for x in sorted(safe, key=lambda a: a["median"])]
    return ranked + [
        x for x in CFG["chunks"] if x not in CFG["timing_candidates"]
    ], trials


def preflight(work, basic, bars, train, devrows, orders, info, device):
    if (work / "plan-receipt.json").exists():
        plan = plan_read(work)
        if any(plan.get(k) != v for k, v in basic.items()):
            raise RuntimeError("Different execution identity")
        print(
            "Already verified. Reusing locked plan",
            plan["steps"],
            plan["estimate_seconds"] / 3600,
            "hours",
        )
        return
    if list(work.glob("*-seed-*/latest.json")):
        raise RuntimeError("Restore original plan receipt first")
    require_space(work, 10)
    ranked, trials = tune(basic, bars, train, orders, device)
    for chunk in ranked:
        try:
            plan = attempt(
                work, basic, bars, train, devrows, orders, info, device, chunk
            )
        except torch.cuda.OutOfMemoryError:
            print(
                "Insufficient memory for this chunk; retry next qualified partition",
                flush=True,
            )
            continue
        plan["throughput_trials"] = trials
        save(work / "plan.json", plan)
        save(work / "plan-receipt.json", stamp(work / "plan.json"))
        print(
            f"Preflight passed. 2 seeds x 2 arms x {plan['steps']} updates; each 4 x 512 prefixes, chunk={chunk}, guarded {plan['estimate_seconds'] / 3600:.2f}h. Formal training NOT started.",
            flush=True,
        )
        return
    raise RuntimeError("No qualified prefix partition; no plan authorized")


def run_seed(work, plan, seed, bars, train, cal, devrows, info, order, device):
    arm = plan["arm"]
    tag = f"{arm}-seed-{seed}"
    folder = work / tag
    folder.mkdir(parents=True, exist_ok=True)
    steps = plan["steps"]
    unit = plan["unit"]
    q, tick = quotes(bars, cal, info)
    # Re-use a predeclared panel of early training examples only for the learning curve.
    fit_ids = order[:8].reshape(-1).tolist()
    fit_q, fit_tick = quotes(bars, [train[i] for i in fit_ids], info)

    def observe(record):
        path = folder / f"calibration-{record['step']}.npz"
        record["monitor"] = monitor(net, q, tick, unit, device, path)
        record["sample"] = stamp(path)
        record["fit"] = monitor(net, fit_q, fit_tick, unit, device)

    def progress():
        curve = []
        for record in history:
            if "monitor" not in record:
                continue
            k = str(net.n)
            curve.append(
                dict(
                    step=record["step"],
                    fit=record["fit"][k],
                    calibration=record["monitor"][k],
                    output_gradient=record.get("audit", {}).get("distance_gradients"),
                )
            )
        save(
            folder / "learning.json",
            dict(tag=tag, plan=digest(plan), steps=steps, curve=curve),
        )

    if (folder / "latest.json").is_file():
        net, opt, done, history = resume(folder, plan, seed, device)
    else:
        net, opt = start(seed, device)
        if fingerprint(net) != plan["initial"][str(seed)]:
            raise ValueError("initialization drift")
        done = 0
        history = [dict(step=0, fit_indices=fit_ids)]
        observe(history[0])
    for record in history:
        if "monitor" in record:
            check(folder / f"calibration-{record['step']}.npz", record["sample"])
    progress()
    if done != history[-1]["step"] or history[0]["fit_indices"] != fit_ids:
        raise ValueError("Curve offset mismatch")
    print(f"{arm} seed {seed} from {done} to {steps}", flush=True)
    costs = []
    t = clock(device)
    for step in range(done + 1, steps + 1):
        p = batch(bars, train, order, step, device)
        result = advance(
            net,
            opt,
            p,
            unit,
            plan["chunk"],
            plan["beta"],
            step,
            steps,
            mark(step, steps),
            arm,
        )
        costs.append([result[k] for k in ("price", "length", "grad")])
        if mark(step, steps) or step % 32 == 0 or step % CFG["checkpoint_every"] == 0:
            result["means"] = np.mean(costs, axis=0).tolist()
            result["seconds"] = clock(device) - t
            costs = []
            print(
                f"{arm} seed={seed} step={step}/{steps} price,length,grad={np.round(result['means'], 5)} seconds={result['seconds']:.1f}",
                flush=True,
            )
            history.append(result)
            t = clock(device)
        if step in milestones(steps):
            if history[-1]["step"] != step:
                raise AssertionError("Monitor outside history")
            observe(result)
            print(
                "Calibration joint at maximum length",
                result["monitor"][str(net.n)]["joint"],
                flush=True,
            )
        if step % CFG["checkpoint_every"] == 0 or step in milestones(steps):
            persist(
                folder,
                net,
                opt,
                step,
                plan,
                seed,
                history,
                milestone=step in milestones(steps),
            )
            require_space(work, 2)
            if step in milestones(steps):
                progress()
                print(
                    f"{tag} step={step}: {step * CFG['batch']} windows, old64/near64",
                    result["monitor"][str(net.n)]["oldest_eighth"],
                    result["monitor"][str(net.n)]["newest_eighth"],
                    flush=True,
                )
                t = clock(device)
    for r in history:
        if "sample" in r:
            check(folder / f"calibration-{r['step']}.npz", r["sample"])
    if [item["step"] for item in history if "monitor" in item] != [
        0,
        *milestones(steps),
    ]:
        raise ValueError("Incomplete learning curve")
    loaded, loaded_opt, _, _ = resume(folder, plan, seed, device)
    torch.testing.assert_close(net.state_dict(), loaded.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        opt.state_dict(), loaded_opt.state_dict(), rtol=0, atol=0
    )
    del loaded, loaded_opt
    save(folder / "history.json", history)
    net.eval()
    initial, _ = start(seed, device)
    q, tick = quotes(bars, devrows, info)
    result = evaluate(
        net,
        initial,
        q,
        tick,
        devrows,
        unit,
        plan["typical"],
        device,
        plan["stats"]["support"],
        folder,
    )
    result.update(
        seed=seed,
        arm=arm,
        identity=digest(plan),
        steps=steps,
        initial=plan["initial"][str(seed)],
    )
    save(folder / "results.json", result)
    extras = {
        k: folder / k
        for k in (
            "history.json",
            "results.json",
            "observations.npz",
            "isolated.npz",
            "examples.npz",
            "trace.npz",
            "all-prefixes.npz",
        )
    }
    extras["learning.json"] = folder / "learning.json"
    for r in history:
        if "monitor" in r:
            item = folder / f"calibration-{r['step']}.npz"
            check(item, r["sample"])
            extras[item.name] = item
    extras["addresses.json"] = work / "addresses.json"
    extras["matrix.json"] = work / "plan.json"
    extras["matrix-receipt.json"] = work / "plan-receipt.json"
    for step in milestones(steps):
        if step < steps:
            asset = folder / f"snapshot-{step}.pt"
            check(asset, read(folder / f"snapshot-{step}.json"))
            extras[asset.name] = asset
            extras[f"snapshot-{step}.json"] = folder / f"snapshot-{step}.json"
    if (ROOT / "delivery-ticks.json").is_file():
        extras["delivery-ticks.json"] = ROOT / "delivery-ticks.json"
    receipt = deliver(
        folder,
        work / "download" / f"distance-{tag}.tar.gz",
        plan,
        batch(bars, train, order, steps, device),
        False,
        device,
        extras,
    )
    return result, receipt


def run(work, basic, bars, train, cal, devrows, orders, info, device):
    plan = plan_read(work)
    if (
        any(plan.get(k) != v for k, v in basic.items())
        or any(len(order) != plan["steps"] for order in orders.values())
        or plan["steps"] * CFG["batch"] != CFG["epochs"] * CFG["windows"]
    ):
        raise RuntimeError("Mismatched plan, release, GPU, software or addresses")
    if (work / "complete.json").exists():
        complete = read(work / "complete.json")
        if complete["identity"] != digest(plan):
            raise ValueError("stale result")
        check(work / "download" / "distance-review.tar.gz", complete["review"])
        if set(complete["receipts"]) != {
            f"{a}-seed-{s}" for s in CFG["seeds"] for a in CFG["arms"]
        }:
            raise ValueError("incomplete matrix")
        for record in complete["receipts"].values():
            check(work / "download" / record["archive"], record)
        print("Run completed previously. No training started.")
        return
    require_space(work, 5)
    receipts = {}
    scores = {}
    pairs = {}
    files = {k: work / k for k in ("plan.json", "plan-receipt.json", "addresses.json")}
    for seed in CFG["seeds"]:
        panels = {}
        for arm in CFG["arms"]:
            tag = f"{arm}-seed-{seed}"
            folder = work / tag
            cell = dict(plan, arm=arm)
            if (folder / "export-receipt.json").is_file():
                rec = read(folder / "export-receipt.json")
                if (
                    rec["archive"] != f"distance-{tag}.tar.gz"
                    or rec["step"] != plan["steps"]
                    or not rec["clean"]
                    or rec["pilot"]
                ):
                    raise ValueError("Not a final archive")
                check(work / "download" / rec["archive"], rec)
                for key, record in rec["reports"].items():
                    check(folder / key, record)
                data = read(folder / "results.json")
            else:
                data, rec = run_seed(
                    work,
                    cell,
                    seed,
                    bars,
                    train,
                    cal,
                    devrows,
                    info,
                    orders[seed],
                    device,
                )
            if (
                data["identity"] != digest(cell)
                or data["arm"] != arm
                or data["initial"] != plan["initial"][str(seed)]
                or data["seed"] != seed
            ):
                raise ValueError("Stale or unmatched evaluation")
            receipts[tag] = rec
            scores[tag] = data["decision"]
            panels[arm] = data
            for t in [0, *milestones(plan["steps"])]:
                k = f"calibration-{t}.npz"
                files[f"{tag}/{k}"] = folder / k
            for k in (
                "learning.json",
                "history.json",
                "results.json",
                "export-receipt.json",
                "examples.npz",
                "trace.npz",
                "all-prefixes.npz",
                "latest.json",
            ):
                files[f"{tag}/{k}"] = folder / k
        pairs[str(seed)] = contrast(devrows, panels["original"], panels["distance"])
        save(work / f"paired-{seed}.json", pairs[str(seed)])
        files[f"paired-{seed}.json"] = work / f"paired-{seed}.json"
    decision = dict(
        checks=scores,
        matched=pairs,
        outcome=conclude(pairs),
        original_floors_both={
            a: all(scores[f"{a}-seed-{s}"]["all_views_and_wick"] for s in CFG["seeds"])
            for a in CFG["arms"]
        },
        every_prefix_both={
            a: all(
                scores[f"{a}-seed-{s}"]["all_bars_of_all_prefixes"]
                for s in CFG["seeds"]
            )
            for a in CFG["arms"]
        },
        meaning="Relative distance evidence, absolute diagnostic floors and full reconstruction are separate.",
        promotion=False,
        independent_holdout=False,
        off_instance_verified=False,
    )
    save(work / "decision.json", decision)
    files["decision.json"] = work / "decision.json"
    dest = work / "download" / "distance-review.tar.gz"
    pack(dest, files)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        unpack(dest, Path(tmp))
    save(
        work / "complete.json",
        dict(receipts=receipts, review=stamp(dest), identity=digest(plan)),
    )
    print(
        "Complete. Review:",
        dest,
        decision["outcome"],
        "diagnostic floors",
        decision["original_floors_both"],
        "complete readback",
        decision["every_prefix_both"],
        "no promotion",
        flush=True,
    )


def execute(action, work):
    device, source = setup()
    print("Published source", source, "work", work, flush=True)
    bars, train, cal, devrows, info, stats0 = prepare_data(work)
    if len(train) != CFG["windows"]:
        raise ValueError("Window count")
    orders = {s: schedule(len(train), s) for s in CFG["seeds"]}
    if {str(k): signature(v) for k, v in orders.items()} != CFG["schedule_sha"]:
        raise ValueError("Schedule identity changed")
    for v in orders.values():
        for e in v.reshape(CFG["epochs"], -1):
            if not np.array_equal(np.sort(e), np.arange(len(train))):
                raise ValueError("pass incomplete")
    print(
        "Full passes per run",
        CFG["epochs"],
        "steps",
        len(orders[CFG["seeds"][0]]),
        "no wall deadline",
        flush=True,
    )
    # Stable calibration panel independent of scores or training samples.
    cal = sorted(cal, key=digest)[:32]
    addr = dict(
        train=train,
        calibration_monitor=cal,
        development=devrows,
        schedules={str(k): v.tolist() for k, v in orders.items()},
    )
    if not (work / "addresses.json").exists() and action == "preflight":
        save(work / "addresses.json", addr)
    if read(work / "addresses.json") != addr:
        raise ValueError("Different address list")
    if (
        stats0["address"] != CFG["address_sha"]
        or stats0["tick_values"] != CFG["tick_sha"]
    ):
        raise ValueError("Unexpected panel or contract tick")
    unit = stats0["unit"]
    typical = stats(raw(bars, sorted(train, key=digest)[:4096]))
    basic = dict(
        source=source,
        stats=stats0,
        protocol=CFG,
        architecture=architecture(),
        addresses=stamp(work / "addresses.json"),
        unit=unit,
        typical=typical,
        synthetic=False,
        order={str(k): signature(v) for k, v in orders.items()},
    )
    if action == "preflight":
        preflight(work, basic, bars, train, devrows, orders, info, device)
    else:
        run(work, basic, bars, train, cal, devrows, orders, info, device)


def main():
    if sys.argv[1:] not in (["preflight"], ["run"]):
        raise SystemExit("preflight | run")
    action = sys.argv[1]
    work = Path(os.environ["BABEL_WORK"])
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running, no second instance started")

        def stop(sig, frame):
            raise KeyboardInterrupt(f"signal {sig}")

        signal.signal(signal.SIGTERM, stop)
        try:
            execute(action, work)
        except BaseException as exc:
            interrupted(work, action, exc)
            raise


if __name__ == "__main__":
    main()
