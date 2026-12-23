"""Operator-controlled paired GPU diagnosis. Preflight and run are disjoint."""

import fcntl
import gc
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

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


def mark(t, steps):
    return t in (1, steps // 4, steps // 2, 3 * steps // 4, steps)


def choose(secs, overhead):
    # Fixed lower bound. The same decision for BOTH seeds before any scored development read.
    for target in CFG["targets"]:
        forecast = 2 * target * secs
        guarded = 1.35 * (forecast + overhead) + 600
        print(
            f"Two seeds x {target}: updates {forecast / 3600:.2f}h, other {overhead / 3600:.2f}h, guarded {guarded / 3600:.2f}h",
            flush=True,
        )
        if guarded <= 3600 * CFG["hours"]:
            return target, guarded
    raise RuntimeError(
        "Minimum paired budget exceeds admission limit. No plan authorized."
    )


def smoke(net, x, unit, chunk, device):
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
        costs, _ = gradients(net, x[:1], unit, c, 1.0)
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
    delta = smoke(net, x, unit, chunk, dev)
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
        )
        duration = clock(dev) - begin
        if step == 1:
            audit = r["audit"]
        elif step >= 3:
            timings.append(duration)
    persist(folder, net, opt, 6, plan, seed, [])
    # Resume fixture from the true next minibatch. Verify the uninterrupted step too.
    nxt = batch(bars, train, order, 7, dev)
    advance(net, opt, nxt, unit, chunk, plan["beta"], 7, plan["steps"])
    recovered, other, count, _ = resume(folder, plan, seed, dev)
    advance(recovered, other, nxt, unit, chunk, plan["beta"], count + 1, plan["steps"])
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
        f"Pilot {seed}: full update p90={speed:.3f}s, peak reserved={peak:.2f} GiB, clean export {replay:.1f}s",
        flush=True,
    )
    return dict(
        seed=seed,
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
        steps=max(CFG["targets"]),
    )
    root = work / "pilots" / f"{time.time_ns()}-{chunk}"
    pilots = [
        pilot(root / str(s), plan, bars, train, orders[s], s, device)
        for s in CFG["seeds"]
    ]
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
    overhead = 2 * (
        devtime * np.ceil(len(devrows) / len(rows))
        + mon * 24
        + max(r["replay"] for r in pilots)
        + 180
    )
    cap = basic["source"]["cap"] / GIB
    peak = torch.cuda.max_memory_reserved(device) / GIB
    if peak > 0.94 * cap:
        raise torch.cuda.OutOfMemoryError("under 6% safety headroom")
    steps, guard = choose(max(r["p90"] for r in pilots), overhead)
    plan.update(
        steps=steps,
        estimate_seconds=guard,
        pilots=pilots,
        peak_gib=peak,
        pilot_eval_seconds=devtime,
    )
    return plan


def plan_read(work):
    check(work / "plan.json", read(work / "plan-receipt.json"))
    return read(work / "plan.json")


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
    if list(work.glob("seed-*/latest.json")):
        raise RuntimeError("Restore original plan receipt first")
    require_space(work, 5)
    for chunk in CFG["chunks"]:
        try:
            plan = attempt(
                work, basic, bars, train, devrows, orders, info, device, chunk
            )
        except torch.cuda.OutOfMemoryError:
            print(
                "Insufficient memory for this chunk; retry smaller exact partition",
                flush=True,
            )
            continue
        save(work / "plan.json", plan)
        save(work / "plan-receipt.json", stamp(work / "plan.json"))
        print(
            f"Preflight passed. 2 x {plan['steps']} updates; each 4 x 512 prefixes, chunk={chunk}, guarded {plan['estimate_seconds'] / 3600:.2f}h. Formal training NOT started.",
            flush=True,
        )
        return
    raise RuntimeError("No qualified prefix partition; no plan authorized")


def run_seed(work, plan, seed, bars, train, cal, devrows, info, order, device):
    folder = work / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    steps = plan["steps"]
    unit = plan["unit"]
    q, tick = quotes(bars, cal, info)
    # Re-use a predeclared panel of early training examples only for the learning curve.
    fit_ids = order[:8].reshape(-1).tolist()
    fit_q, fit_tick = quotes(bars, [train[i] for i in fit_ids], info)
    if (folder / "latest.json").is_file():
        net, opt, done, history = resume(folder, plan, seed, device)
    else:
        net, opt = start(seed, device)
        done = 0
        history = [
            dict(
                step=0,
                fit_indices=fit_ids,
                monitor=monitor(net, q, tick, unit, device),
                fit=monitor(net, fit_q, fit_tick, unit, device),
            )
        ]
    if done != history[-1]["step"] or history[0]["fit_indices"] != fit_ids:
        raise ValueError("Curve offset mismatch")
    print(f"seed {seed} from {done} to {steps}", flush=True)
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
        )
        costs.append([result[k] for k in ("price", "length", "grad")])
        if step == 1 or step % 32 == 0:
            result["means"] = np.mean(costs, axis=0).tolist()
            result["seconds"] = clock(device) - t
            costs = []
            print(
                f"seed={seed} step={step}/{steps} price,length,grad={np.round(result['means'], 5)} seconds={result['seconds']:.1f}",
                flush=True,
            )
            history.append(result)
            t = clock(device)
        if step % (steps // 4) == 0:
            if history[-1]["step"] != step:
                raise AssertionError("Monitor outside history")
            result["monitor"] = monitor(net, q, tick, unit, device)
            result["fit"] = monitor(net, fit_q, fit_tick, unit, device)
            print(
                "Calibration joint at maximum length",
                result["monitor"][str(net.n)]["joint"],
                flush=True,
            )
        if step % CFG["checkpoint_every"] == 0 or step == steps:
            persist(folder, net, opt, step, plan, seed, history)
            require_space(work, 2)
    if [item["step"] for item in history if "monitor" in item] != [
        i * steps // 4 for i in range(5)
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
    result.update(seed=seed, identity=digest(plan), steps=steps)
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
    extras["addresses.json"] = work / "addresses.json"
    extras["plan-receipt.json"] = work / "plan-receipt.json"
    if (ROOT / "delivery-ticks.json").is_file():
        extras["delivery-ticks.json"] = ROOT / "delivery-ticks.json"
    receipt = deliver(
        folder,
        work / "download" / f"prefix-price-{seed}.tar.gz",
        plan,
        batch(bars, train, order, steps, device),
        False,
        device,
        extras,
    )
    return result["decision"], receipt


def run(work, basic, bars, train, cal, devrows, orders, info, device):
    plan = plan_read(work)
    if (
        any(plan.get(k) != v for k, v in basic.items())
        or plan["steps"] not in CFG["targets"]
    ):
        raise RuntimeError("Mismatched plan, release, GPU, software or addresses")
    if (work / "complete.json").exists():
        complete = read(work / "complete.json")
        if complete["identity"] != digest(plan):
            raise ValueError("stale result")
        check(work / "download" / "prefix-price-review.tar.gz", complete["review"])
        for record in complete["receipts"].values():
            check(work / "download" / record["archive"], record)
        print("Run completed previously. No training started.")
        return
    require_space(work, 3)
    receipts = {}
    scores = {}
    files = {k: work / k for k in ("plan.json", "plan-receipt.json", "addresses.json")}
    for seed in CFG["seeds"]:
        folder = work / f"seed-{seed}"
        if (folder / "export-receipt.json").is_file():
            rec = read(folder / "export-receipt.json")
            if (
                rec["archive"] != f"prefix-price-{seed}.tar.gz"
                or rec["step"] != plan["steps"]
                or not rec["clean"]
            ):
                raise ValueError("Not a final archive")
            check(work / "download" / rec["archive"], rec)
            for key, record in rec["reports"].items():
                check(folder / key, record)
            data = read(folder / "results.json")
            if data["identity"] != digest(plan):
                raise ValueError("Stale evaluation")
            dec = data["decision"]
        else:
            dec, rec = run_seed(
                work, plan, seed, bars, train, cal, devrows, info, orders[seed], device
            )
        receipts[str(seed)] = rec
        scores[str(seed)] = dec
        for k in (
            "history.json",
            "results.json",
            "export-receipt.json",
            "examples.npz",
            "trace.npz",
            "all-prefixes.npz",
            "latest.json",
        ):
            files[f"seed-{seed}/{k}"] = folder / k
    decision = dict(
        seed_checks=scores,
        passed_both=all(s["all_views_and_wick"] for s in scores.values()),
        all_bars_of_all_prefixes_both=all(
            s["all_bars_of_all_prefixes"] for s in scores.values()
        ),
        meaning="passed_both covers the original nine-view diagnostic floors only. The all-prefix census is separate.",
        promotion=False,
        independent_holdout=False,
        off_instance_verified=False,
    )
    save(work / "decision.json", decision)
    files["decision.json"] = work / "decision.json"
    dest = work / "download" / "prefix-price-review.tar.gz"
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
        "both seeds met diagnostic floors:",
        decision["passed_both"],
        "all bars of every prefix:",
        decision["all_bars_of_all_prefixes_both"],
        "no promotion",
        flush=True,
    )


def execute(action, work):
    device, source = setup()
    print("Published source", source, "work", work, flush=True)
    bars, train, cal, devrows, info, stats0 = prepare_data(work)
    orders = {s: schedule(len(train), s) for s in CFG["seeds"]}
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
        signal.signal(signal.SIGALRM, stop)
        signal.alarm(
            int(
                CFG["hours"] * 3600
                if action == "run"
                else CFG["preflight_minutes"] * 60
            )
        )
        try:
            execute(action, work)
        except BaseException as exc:
            signal.alarm(0)
            interrupted(work, action, exc)
            raise
        finally:
            signal.alarm(0)


if __name__ == "__main__":
    main()
