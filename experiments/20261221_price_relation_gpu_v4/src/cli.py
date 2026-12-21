"""New trials are operator-started on CUDA. Never train from a preflight object."""

from pathlib import Path
import fcntl
import os
import signal
import sys
import tempfile
import time
import shutil
import numpy as np
import torch
from .runtime import GIB, WORKNAME, source, device_setup, sync
from .identity import CFG, ROOT, read, save, check, sha
from .data import market, batch, gather
from .panel import prepare, locked, physical
from .delivery import checkpoint, restore, export, bundle, arrays, stamp
from .matrix import Matrix
from .evaluate import project, evaluate, monitor, baselines, fixed
from .measure import decision
from .charts import publish, FILES
from .dynamics import Watch, support
from .questions import Questions
from .safeguards import regress
from .calibration import calibrate, validate, locked as loss_weights, report
from .wick import trace, twins
from .questions import find_wicks, WICK_GROUPS
from .inference import check as integer_check


def write_plan(
    work, ident, evidence, addresses, stats, synthetic=False, calibration=None
):
    if not synthetic and calibration is None:
        raise ValueError("GPU plan requires training-only calibration")
    arrays(work / "addresses.npz", addresses)
    save(
        work / "plan.json",
        dict(
            source=ident,
            coverage=evidence,
            protocol=CFG,
            **({"calibration": calibration} if calibration is not None else {}),
            timing=stats,
            addresses=stamp(work / "addresses.npz"),
            synthetic=synthetic,
        ),
    )
    save(work / "plan-receipt.json", stamp(work / "plan.json"))
    return sha(work / "plan.json")


def verify(work, ident, evidence, addr):
    f = work / "plan.json"
    check(f, read(work / "plan-receipt.json"))
    p = read(f)
    check(work / "addresses.npz", p["addresses"])
    if (
        p["synthetic"]
        or p["source"] != ident
        or p["protocol"] != CFG
        or locked(p["coverage"]) != locked(evidence)
    ):
        raise ValueError("preflight identity changed; preserve run")
    selected = validate(p["calibration"], {s: addr[f"plan-{s}"] for s in CFG["seeds"]})
    pilots = p["timing"]["pilots"]
    if len(pilots) != len(CFG["seeds"]) or any(
        v["loss_weights"] != selected for v in pilots
    ):
        raise ValueError("inconsistent pilot weights")
    report(p["calibration"]["decision"])
    if p["timing"]["estimated_seconds"] > CFG["wall_estimate_max"]:
        raise ValueError("over budget")
    with np.load(work / "addresses.npz", allow_pickle=False) as a:
        assert set(a.files) == set(addr) and all(
            np.array_equal(a[k], addr[k]) for k in a.files
        )
    return sha(f)


def pilot(work, device, train, stream, seed, ident, info, addr, calibration):
    q = torch.tensor(train.q, device=device)
    seq = torch.tensor(stream, device=device)
    choice = calibration["decision"]
    trial = Matrix(seed, device, choice["weights"])
    print(
        "Trainable parameters per group (trunk, path, delta, mask, relation, pair)",
        [sum(p.numel() for p in parts) for parts in trial.nets["D"].parts()],
        flush=True,
    )
    data = batch(q, seq[0])
    # Full training shape, not one isolated example. Inspect both tails.
    long = torch.stack(
        [q[:, :, :, 0].abs().flatten().argmax(), q[:, :, :, 1].abs().flatten().argmax()]
    )
    for rid in long.tolist():
        pair = rid // 1470
        start = min(223, max(0, rid % 735 - 511))

        item = gather(
            q, torch.tensor([pair], device=device), torch.tensor([start], device=device)
        )
        integer_check(trial.nets["D"], item)
    integer_check(trial.nets["D"], data[0][:4])
    torch.cuda.reset_peak_memory_stats(device)
    counter = regress(trial.nets["D"])
    durations = []
    for i in range(CFG["pilot"]):
        sync(device)
        start = time.monotonic()
        trial.advance(q, seq, i == 0)
        sync(device)
        if i >= 4:
            durations.append(time.monotonic() - start)
    expected = calibration["runs"][choice["selected"]][str(seed)]
    if trial.initial != expected["initial"] or trial.hashes()["D"] != expected["final"]:
        raise ValueError("D pilot differs from selected calibration path")
    net = trial.nets["D"]
    print(
        "Counterexample checks",
        counter,
        "first D trunk shares",
        np.round(trial.log[0]["D"][16:21], 5).tolist(),
        flush=True,
    )
    # Warm-up and timing with training prices only. No calibration or development scores.
    proxy = Questions(
        train.sub(np.linspace(0, len(train) - 1, info["cal"]["pairs"], dtype=int))
    )
    support(proxy)
    watch = Watch(train, stream, proxy, device)
    sync(device)
    tick = time.monotonic()
    watch.snapshot(net)
    sync(device)
    watch_time = time.monotonic() - tick
    del watch, proxy
    # Price readback and actual transport measured separately on training only.
    n = 24
    project(net, q[:2], True)
    sync(device)
    start = time.monotonic()
    project(net, q[:n], True)
    sync(device)
    per_pair = (time.monotonic() - start) / n
    rate = {}
    for kind in ("time", "last", "relative", "segments", "size"):
        start = time.monotonic()
        fixed(q[:n], kind)
        sync(device)
        rate[kind] = (time.monotonic() - start) / n
    # Use true single-wick interventions from training, never calibration/development.
    panel = train.sub(np.arange(128))
    cases = [
        (find_wicks(panel, far, 16, lower), lower) for _, far, lower in WICK_GROUPS
    ]
    sync(device)
    start = time.monotonic()
    edits, at = (
        torch.cat(items) for items in zip(*(twins(q, a, low) for a, low in cases))
    )
    assert ((edits[::2] != edits[1::2]).sum((1, 2)) == 1).all()
    stages = trace(net, edits, at)
    assert np.array_equal(stages["inverse"], stages["source"])
    sync(device)
    per_wick = (time.monotonic() - start) / (len(edits) // 2)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        tmp = Path(tmp)
        token = write_plan(
            tmp, ident, info, addr, {"pilot": True}, calibration=calibration
        )
        checkpoint(tmp / "state", trial, token, {})
        export(tmp, tmp / "state", tmp / "check.tar.gz", trial, train, stream, True)
    stats = dict(
        init=trial.initial,
        loss_weights=list(trial.weights),
        wall_p90=float(np.quantile(durations, 0.9)),
        watch=watch_time,
        counterexamples=counter,
        encode=per_pair,
        baseline=sum(rate.values()),
        wick=per_wick,
        exports=time.monotonic() - start,
        peak=torch.cuda.max_memory_reserved(device) / GIB,
        gradients=trial.observations,
    )
    print(
        f"Pilot {seed} all four {stats['wall_p90']:.3f} s/step; peak {stats['peak']:.2f} GiB, replay verified",
        flush=True,
    )
    return stats


def preflight(work, ident, device, panels, addr, start):
    tr, ca, de, streams, ev = panels
    if (work / "plan-receipt.json").exists():
        verify(work, ident, ev, addr)
        print(
            "Reusing existing passing plan",
            read(work / "plan.json")["timing"]["estimated_seconds"],
        )
        return
    if any(work.glob("seed-*")):
        raise ValueError("No plan for existing seed state")
    ready = time.monotonic() - start
    print("Calibrating on training parents only, no official updates", flush=True)
    tick = time.monotonic()
    calibration = calibrate(tr, streams, device)
    validate(calibration, streams)
    report(calibration["decision"])
    calibration_seconds = time.monotonic() - tick
    save(work / "calibration.json", calibration)
    stats = [
        pilot(work, device, tr, streams[s], s, ident, ev, addr, calibration)
        for s in CFG["seeds"]
    ]

    def peak(k):
        return max(r[k] for r in stats)

    count = len(ca.p) + len(de.p)
    traces = sum(v[0] for region in ev["wick"].values() for v in region.values())
    train = peak("wall_p90") * CFG["steps"] * 2
    evaluate_seconds = count * (
        10 * peak("encode") + peak("baseline")
    ) + 10 * traces * peak("wick")
    monitor_seconds = 8 * (1 + CFG["steps"] // CFG["monitor_every"]) * peak("watch")
    estimate = (
        time.monotonic()
        - start
        + ready
        + 1.35 * (train + evaluate_seconds + monitor_seconds + 2 * peak("exports"))
        + 300
    )
    result = dict(
        pilots=stats,
        calibration_seconds=calibration_seconds,
        training=train,
        evaluation=evaluate_seconds,
        monitoring=monitor_seconds,
        estimated_seconds=estimate,
    )
    print(
        f"2 seeds x 4 arms x {CFG['steps']} updates, updates {train / 60:.1f} min, evaluation estimate {evaluate_seconds / 60:.1f} min, curves {monitor_seconds / 60:.1f} min, guarded total {estimate / 60:.1f} min"
    )
    save(work / "estimate.json", result)
    if estimate > CFG["wall_estimate_max"]:
        raise RuntimeError("Above 150-minute estimate, no plan authorized")
    write_plan(work, ident, ev, addr, result, calibration=calibration)
    print(
        "Preflight passed. No formal updates. Crossed panel diagnostic only.",
        flush=True,
    )


def run_seed(work, train, ca, de, stream, seed, token, device, controls):
    folder = work / f"seed-{seed}"
    dest = work / "download" / f"relation-v4-{seed}.tar.gz"
    if sha(work / "plan.json") != token:
        raise ValueError("plan changed before starting seed")
    weights = loss_weights(read(work / "plan.json"))
    trial, curve = restore(folder, seed, device, token, weights)
    initial = Matrix(seed, device, weights).nets["D"]
    assert (
        trial.initial
        == read(work / "plan.json")["timing"]["pilots"][CFG["seeds"].index(seed)][
            "init"
        ]
    )
    print(
        "Seed",
        seed,
        "all arms at",
        trial.step,
        "initial",
        trial.initial,
        "weights",
        trial.weights,
        flush=True,
    )
    if (folder / "replayed.json").exists():
        assert trial.step == CFG["steps"]
        check(dest, read(folder / "replayed.json"))
        check(folder / "metrics.json", read(folder / "metrics-stamp.json"))
        check(folder / "evidence.npz", read(folder / "evidence-stamp.json"))
        for name in FILES:
            check(folder / name, read(folder / "curves-stamp.json")[name])
        return read(folder / "metrics.json")["verdict"]
    q = torch.tensor(train.q, device=device)
    addresses = torch.tensor(stream, device=device)
    watch = Watch(train, stream, ca, device)
    if not curve:
        first = watch.snapshot(initial)
        first["original"] = monitor({"initial": initial}, q)["initial"]
        curve["0"] = {k: first for k in CFG["arms"]}
    while trial.step < CFG["steps"]:
        trial.advance(q, addresses, inspect=(trial.step == 0))
        s = trial.step
        if s == 1 or s % 128 == 0:
            means = np.array(
                [[r[k][:5] for k in CFG["arms"]] for r in trial.log[-128:]]
            ).mean(0)
            print(
                f"seed={seed} A+B+C+D {s}/{CFG['steps']} path/delta/mask/relation/match",
                means.round(5).tolist(),
                flush=True,
            )
        if s % CFG["monitor_every"] == 0:
            print(
                "Mean weighted trunk shares over last 64 steps",
                {
                    k: np.array([row[k][16:21] for row in trial.log[-64:]])
                    .mean(0)
                    .round(4)
                    .tolist()
                    for k in CFG["arms"]
                },
                flush=True,
            )
            original = monitor(trial.nets, q)
            curve[str(s)] = {
                k: dict(**watch.snapshot(net), original=original[k])
                for k, net in trial.nets.items()
            }
            print(
                "Frozen diagnostic",
                s,
                "held role/context",
                {
                    k: [v["held"][a] for a in ("role", "context")]
                    for k, v in curve[str(s)].items()
                },
                flush=True,
            )
        if s % CFG["checkpoint"] == 0:
            checkpoint(folder, trial, token, curve)
            publish(folder, trial, curve)
    assert trial.step == CFG["steps"]
    publish(folder, trial, curve, final=True)
    del q, addresses, watch
    cq = torch.tensor(ca.p.q, device=device)
    dq = torch.tensor(de.p.q, device=device)
    public = {}
    scores = {}
    proof = {}
    raw = {}
    for k, (coeff, score, info) in controls.items():
        public[k] = info
        scores[k] = score
        for j, m in enumerate(coeff):
            raw[f"{k}_fit{j}"] = m
    for k, model in [("initial", initial), *trial.nets.items()]:
        print("Frozen evaluation", seed, k, flush=True)
        model.eval()
        coeff, score, info, values = evaluate(model, cq, dq, ca, de)
        public[k] = info
        scores[k] = score
        proof[k] = info["price"]
        for j, m in enumerate(coeff):
            raw[f"{k}_fit{j}"] = m
        raw.update({k + "_" + name: v for name, v in values.items()})
        print(
            k,
            "balanced role",
            info["estimate"][0][0],
            "far wick projection",
            info["far"]["projection"],
            flush=True,
        )
    for k, obj in scores.items():
        raw.update({k + "_score_" + name: v for name, v in obj.items()})
    arrays(folder / "evidence.npz", raw)
    verdict = decision(
        scores, proof, de, physical(read(work / "plan.json")["coverage"]["physical"])
    )
    save(
        folder / "metrics.json",
        dict(
            seed=seed,
            token=token,
            loss_weights=list(trial.weights),
            initial=trial.initial,
            arms=public,
            verdict=verdict,
            monitor=curve,
            gradients=trial.observations,
        ),
    )
    save(folder / "metrics-stamp.json", stamp(folder / "metrics.json"))
    save(folder / "evidence-stamp.json", stamp(folder / "evidence.npz"))
    export(work, folder, dest, trial, train, stream)
    print("Restored export", dest, flush=True)
    return verdict


def run(work, ident, device, panels, addr):
    tr, ca, de, streams, ev = panels
    token = verify(work, ident, ev, addr)
    if (work / "complete.json").exists():
        done = read(work / "complete.json")
        assert done["token"] == token
        for r in done["packages"]:
            check(work / "download" / r["name"], r)
        print("Already complete. Verified packages, no updates.")
        return
    controls = baselines(
        ca, de, torch.tensor(ca.p.q, device=device), torch.tensor(de.p.q, device=device)
    )
    results = [
        run_seed(work, tr, ca, de, streams[s], s, token, device, controls)
        for s in CFG["seeds"]
    ]
    decision_record = dict(
        token=token,
        calibration=read(work / "plan.json")["calibration"]["decision"],
        seeds=results,
        scope="mechanism_only",
        promotion=False,
        final_opened=False,
        relation_supported=all(
            r["price_protected"] and r["role_gate"] and r["context_gate"]
            for r in results
        ),
        pairing_quiet_protected=all(r["pair_quiet_protected"] for r in results),
        cross="diagnostic_only",
        unresolved="opposed",
    )
    save(work / "decision.json", decision_record)
    entries = {
        k: work / k
        for k in ("decision.json", "plan.json", "plan-receipt.json", "addresses.npz")
    }
    packs = []
    for s in CFG["seeds"]:
        folder = work / f"seed-{s}"
        for name in (
            "metrics.json",
            "evidence.npz",
            "replayed.json",
            "curves-stamp.json",
            *FILES,
        ):
            entries[f"seed-{s}/" + name] = folder / name
        packs.append(read(folder / "replayed.json"))
    review = bundle(work / "download/price-relation-v4-review.tar.gz", entries)
    save(work / "complete.json", dict(token=token, packages=packs + [review]))
    print(
        "Complete", decision_record["relation_supported"], "review", review, flush=True
    )


def main():
    if not __debug__ or sys.argv[1:] not in (["preflight"], ["run"]):
        raise ValueError("preflight or run required, no -O")
    work = Path(os.environ["BABEL_WORK"]).resolve()
    if work.name != WORKNAME:
        raise ValueError("independent work folder required")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def stop(*_):
            raise KeyboardInterrupt("requested stop")

        signal.signal(signal.SIGTERM, stop)
        start = time.monotonic()
        try:
            device = device_setup()
            ident = source(device)
            print("Release and GPU", ident, "output", work, flush=True)
            panels = prepare(*market(work))
            tr, ca, de, streams, ev = panels
            if support(ca) != read(ROOT / "configs/monitor.json"):
                raise ValueError("calibration monitor addresses changed")
            if locked(ev) != read(ROOT / "configs/addresses.json"):
                raise ValueError("panel identity changed")
            print(
                "Train, calibration, development",
                len(tr),
                len(ca.p),
                len(de.p),
                "cross secondary",
                ev["support"]["cross"],
                "wicks",
                ev["wick"],
                flush=True,
            )
            if shutil.disk_usage(work).free < 4 * GIB:
                raise OSError("Need 4 GiB free after cache")
            addr = {f"plan-{s}": x for s, x in streams.items()}
            for key, p in [("train", tr), ("cal", ca.p), ("dev", de.p)]:
                addr[key] = p.starts
            for name, t in [("cal", ca), ("dev", de)]:
                for k, x in t.wicks.items():
                    addr[name + "-" + k] = x
            if sys.argv[1] == "preflight":
                preflight(work, ident, device, panels, addr, start)
            else:
                run(work, ident, device, panels, addr)
        except BaseException as exc:
            save(
                work / f"interrupted-{time.time_ns()}.json",
                dict(reason=repr(exc), complete=False),
            )
            raise


if __name__ == "__main__":
    main()
