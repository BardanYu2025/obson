"""Single-operator CUDA matrix. A successful plan never starts a run."""

import hashlib
import fcntl
import os
import sys
import signal
import shutil
import time
import traceback
from pathlib import Path
from .batches import epoch, fingerprint as address_hash
from .evaluate import evaluate, compare, exposure
from .identity import ROOT, CFG, check, save, read, digest, stamp
from .price import monitor, monitor_data
from .train import apply_start, certify, addresses
from .storage import load
from .storage import write
from .preflight import verify, preflight, display, approved
from .runtime import setup, GIB
from .storage import checkpoint, resume, proof, package, export
from .train import initialize, update, rate
from .tape import market


def points():
    sizes = [e["steps"] for e in read(ROOT / "configs/coverage.json")["epochs"]]
    return {
        0,
        1,
        128,
        256,
        512,
        1024,
        *[sum(sizes[:i]) for i in range(1, len(sizes) + 1)],
    }


def curve(net, source, folder, step, records):
    net.eval()
    report = monitor(net, source, step)
    records[str(step)] = report
    print(
        "Training monitor",
        step,
        "full/old/recent MAE bp",
        report["views"]["1-512"]["mae"],
        flush=True,
    )
    save(folder / "learning.json", records)
    net.train()


def start(plan, seed, dev, arm, mats):
    net, opt = initialize(seed, dev)
    initial = apply_start(net, opt, arm, mats)
    assert (
        initial
        == plan["starts"][str(seed)]["init"][arm]
        == plan["pilots"][f"{seed}-{arm}"]["init"]
    )
    return net, opt


def confirm_step(log, rows, step):
    bars = int(rows[:, 1].sum())
    assert log["step"] == step and log["lr"] == rate(step)
    assert (
        log["address"]
        == hashlib.sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest()
    )
    assert (
        log["bars"] == bars
        and log["windows"] == len(rows)
        and log["fields"] == 7 * bars - len(rows)
    )


def one(work, data, dev, seed, arm, plan, mats):
    key = digest([plan, seed, arm])
    folder = work / f"seed-{seed}-{arm}"
    folder.mkdir(exist_ok=True)
    done = folder / "complete.json"
    if done.exists():
        rec = read(done)
        assert rec["key"] == key
        check(work / "download" / f"write-start-{seed}-{arm}.tar.gz", rec["export"])
        for name, s in rec["records"].items():
            check(folder / name, s)
        print("Reusing verified complete seed", seed, flush=True)
        return rec
    net, opt = start(plan, seed, dev, arm, mats)
    source = monitor_data(data)
    step, history = resume(folder, net, opt, seed, key)
    print("Seed", seed, arm, "resume", step, "target", CFG["steps"], flush=True)
    records = read(folder / "learning.json") if step else {}
    records = {k: v for k, v in records.items() if int(k) <= step}
    if not step:
        curve(net, source, folder, 0, records)
    assert {int(k) for k in records} == {s for s in points() if s <= step}
    offset = 0
    marks = points()
    for e in range(CFG["epochs"]):
        order = epoch(data, seed, e)
        assert address_hash(order) == read(ROOT / "configs/orders.json")[str(seed)][e]
        for i, rows in enumerate(order, 1):
            if offset + i <= step:
                confirm_step(history[offset + i - 1], rows, offset + i)
                continue
            assert step + 1 == offset + i
            failure = None
            try:
                item = update(
                    net,
                    opt,
                    data,
                    rows,
                    plan["budget"],
                    step + 1,
                    step == offset or step + 1 in marks,
                )
            except RuntimeError as exc:
                if "non-finite" not in str(exc):
                    raise
                failure = str(exc)
            if failure:
                from .incident import diagnose

                report = dict(error=failure, step=step + 1, seed=seed, arm=arm)
                target = folder / f"nonfinite-{step + 1}-{time.time_ns()}.json"
                save(target, report)
                report["trace"] = diagnose(net, data, rows, plan["budget"], False)
                save(target, report)
                print("Nonfinite gradient", target, report, flush=True)
                raise FloatingPointError(
                    f"Nonfinite gradient at step {step + 1}. Kept checkpoint. {target}"
                )
            step += 1
            confirm_step(item, rows, step)
            history.append(item)
            if step == 1 or step % 32 == 0 or step in marks:
                print(
                    f"seed={seed} arm={arm} epoch={e + 1}/8 step={step}/{CFG['steps']} losses={item['loss']} gradients={item['gradient']}",
                    flush=True,
                )
            if step in marks:
                curve(net, source, folder, step, records)
            if step % CFG["checkpoint"] == 0 or step in marks:
                if shutil.disk_usage(work).free < 2 * GIB:
                    raise OSError("Low disk, keeping previous checkpoint")
                checkpoint(folder, net, opt, seed, key, step, history)
        offset += len(order)
    assert step == offset == len(history) == CFG["steps"]
    totals = read(ROOT / "configs/coverage.json")["total_per_seed"]
    assert sum(h["windows"] for h in history) == totals["full"] + totals["cold"]
    assert sum(h["fields"] for h in history) == totals["total_fields"]
    assert sum(h["bars"] for h in history) == totals["valid"]
    save(folder / "history.json", history)
    final = folder / f"step-{step}.pt"
    check(final, read(folder / "latest.json")["stamp"])
    proof(net, opt, final, data, dev, seed)
    write(folder / "public.pt", net.state_dict())
    scores = folder / "scores"
    scores.mkdir(exist_ok=True)
    zero, _ = start(plan, seed, dev, arm, mats)
    zero.eval()
    net.eval()
    evaluate(net, zero, data, scores)
    bundle = export(work, folder, seed, arm)
    rec = dict(
        key=key,
        seed=seed,
        steps=step,
        arm=arm,
        exposure=exposure(history),
        export=bundle,
        records={
            str(p.relative_to(folder)): stamp(p)
            for p in [
                folder / "history.json",
                folder / "learning.json",
                *scores.glob("*"),
            ]
            if not p.name.startswith(".")
        },
    )
    save(done, rec)
    print("Verified seed archive", bundle, flush=True)
    return rec


def run(work, data, dev, plan):
    if (work / "complete.json").exists():
        last = read(work / "complete.json")
        assert last["key"] == digest(plan)
        for f in last["archives"]:
            check(work / "download" / f["name"], f)
        print("Complete. Existing archives verified.")
        return
    result = []
    pairs = {}
    items = {}
    for seed in CFG["seeds"]:
        mats = load(work / f"start-{seed}.pt")
        mark = plan["starts"][str(seed)]
        assert addresses(data, seed).tolist() == mark["addresses"]
        assert all(mark[k] == v for k, v in certify(seed, dev, mats).items())
        left, right = [one(work, data, dev, seed, a, plan, mats) for a in CFG["arms"]]
        assert left["exposure"] == right["exposure"]
        assert (
            left["arm"] == "A"
            and right["arm"] == "B"
            and left["steps"] == right["steps"] == CFG["steps"]
        )
        result.extend([left, right])
        dirs = [work / f"seed-{seed}-{a}" for a in CFG["arms"]]
        pairs[str(seed)] = compare(*(d / "scores" for d in dirs))
        for d in dirs:
            for p in [
                d / "complete.json",
                d / "learning.json",
                d / "history.json",
                *(d / "scores").glob("*"),
            ]:
                if not p.name.startswith("."):
                    items[str(p.relative_to(work))] = p
    report = dict(
        runs=result,
        pairs=pairs,
        replace_start=all(x["relative"] for x in pairs.values()),
        promotion=False,
        holdout=False,
    )
    save(work / "comparison.json", report)
    for f in ["plan.json", "plan-receipt.json", "incident.json", "comparison.json"]:
        items[f] = work / f
    review = package(work / "download/write-start-v2-review.tar.gz", items)
    save(
        work / "complete.json",
        dict(key=digest(plan), archives=[review, *[r["export"] for r in result]]),
    )
    print("Complete", pairs, "download", review, flush=True)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("preflight", "run"):
        raise SystemExit("preflight or run")
    cmd = sys.argv[1]
    work = Path(os.environ["BABEL_WORK"]).resolve()
    work.mkdir(parents=True, exist_ok=True)

    def terminate(*args):
        raise KeyboardInterrupt("stop requested")

    signal.signal(signal.SIGTERM, terminate)
    with (work / "owner.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "Another process owns this experiment. No second training started."
            )
        try:
            dev, ident = setup()
            print("Verifying study partitions and schedule at", work, flush=True)
            data = market(work)
            orders = verify(data)
            if cmd == "preflight":
                if (work / "plan-receipt.json").exists():
                    display(approved(work, ident, orders))
                elif any(work.glob("seed-*")):
                    raise ValueError("Missing plan for existing checkpoints")
                else:
                    preflight(work, data, dev, ident, orders)
                print("No formal training started.", flush=True)
            else:
                run(work, data, dev, approved(work, ident, orders))
        except BaseException:
            save(
                work / f"interrupted-{time.time_ns()}.json",
                dict(
                    command=cmd,
                    error=traceback.format_exc(),
                    last=[str(p) for p in work.glob("seed-*/latest.json")],
                ),
            )
            raise


if __name__ == "__main__":
    main()
