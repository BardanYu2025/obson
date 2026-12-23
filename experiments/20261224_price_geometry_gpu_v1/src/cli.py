"""Single-operator CUDA matrix. A successful plan never starts a run."""

import fcntl
import os
import sys
import signal
import shutil
import time
import traceback
from pathlib import Path
from .batches import epoch, fingerprint as address_hash
from .evaluate import evaluate
from .identity import ROOT, CFG, check, save, read, digest, stamp
from .price import monitor
from .public import public_weights
from .storage import write
from .preflight import verify, preflight, display, approved
from .runtime import setup, GIB
from .storage import checkpoint, resume, proof, package, export
from .train import initialize, update, fingerprint
from .tape import market


def points():
    sizes = [e["steps"] for e in read(ROOT / "configs/coverage.json")["epochs"]]
    return {
        0,
        (sizes[0] + 3) // 4,
        (sizes[0] + 1) // 2,
        *[sum(sizes[:i]) for i in range(1, len(sizes) + 1)],
    }


def curve(net, data, folder, step, records):
    print("Monitoring training and calibration", step, flush=True)
    net.eval()
    records[str(step)] = {
        s: monitor(net, data, s, folder, step) for s in ["train", "calibration"]
    }
    report = records[str(step)]["calibration"]
    print(
        "Calibration",
        step,
        "joint/far",
        report["joint"],
        report["far"],
        "max drift bp",
        report["precision"]["max_drift_bp"],
        "order",
        {k: r["equal"] for k, r in report["order"].items()},
        flush=True,
    )
    save(folder / "learning.json", records)
    net.train()


def one(work, data, dev, seed, plan):
    key = digest(plan)
    folder = work / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    done = folder / "complete.json"
    if done.exists():
        rec = read(done)
        assert rec["key"] == key
        check(work / "download" / f"geometry-{seed}.tar.gz", rec["export"])
        for name, s in rec["records"].items():
            check(folder / name, s)
        print("Reusing verified complete seed", seed, flush=True)
        return rec
    net, opt = initialize(seed, dev)
    assert fingerprint(net) == plan["pilots"][str(seed)]["init"]
    fixed = fingerprint(net.fixed)
    step, history = resume(folder, net, opt, seed, key)
    print("Seed", seed, "resume", step, "target", CFG["steps"], flush=True)
    records = read(folder / "learning.json") if step else {}
    records = {k: v for k, v in records.items() if int(k) <= step}
    if not step:
        curve(net, data, folder, 0, records)
    assert {int(k) for k in records} == {s for s in points() if s <= step}
    offset = 0
    marks = points()
    for e in range(CFG["epochs"]):
        order = epoch(data, seed, e)
        assert address_hash(order) == read(ROOT / "configs/orders.json")[str(seed)][e]
        for i, rows in enumerate(order, 1):
            if offset + i <= step:
                continue
            assert step + 1 == offset + i
            item = update(
                net, opt, data, rows, plan["budget"], step + 1, step == offset
            )
            step += 1
            history.append(item)
            if step == 1 or step % 32 == 0 or step in marks:
                print(
                    f"seed={seed} epoch={e + 1}/8 step={step}/{CFG['steps']} losses={item['loss']} gradients={item['gradient']}",
                    flush=True,
                )
            if step in marks:
                curve(net, data, folder, step, records)
            if step % CFG["checkpoint"] == 0 or step in marks:
                assert fingerprint(net.fixed) == fixed
                if shutil.disk_usage(work).free < 2 * GIB:
                    raise OSError("Low disk, keeping previous checkpoint")
                checkpoint(folder, net, opt, seed, key, step, history)
        offset += len(order)
    assert (
        step == offset == len(history) == CFG["steps"]
        and fingerprint(net.fixed) == fixed
    )
    save(folder / "history.json", history)
    final = folder / f"step-{step}.pt"
    check(final, read(folder / "latest.json")["stamp"])
    proof(net, opt, final, data, dev, seed)
    write(folder / "public.pt", public_weights(net))
    scores = folder / "scores"
    scores.mkdir(exist_ok=True)
    zero, _ = initialize(seed, dev)
    net.eval()
    result = evaluate(net, zero, data, scores)
    bundle = export(work, folder, seed)
    rec = dict(
        key=key,
        seed=seed,
        steps=step,
        decision=result["decision"],
        export=bundle,
        records={
            str(p.relative_to(folder)): stamp(p)
            for p in [folder / "learning.json", *scores.glob("*")]
            if not p.name.startswith(".")
        },
    )
    save(done, rec)
    print("Verified seed archive", bundle, "decision", rec["decision"], flush=True)
    return rec


def run(work, data, dev, plan):
    if (work / "complete.json").exists():
        last = read(work / "complete.json")
        assert last["key"] == digest(plan)
        for f in last["archives"]:
            check(work / "download" / f["name"], f)
        print("Complete. Existing archives verified.")
        return
    result = [one(work, data, dev, s, plan) for s in CFG["seeds"]]
    report = dict(
        seeds=result,
        replicated={
            k: all(z["decision"]["checks"][k] for z in result)
            for k in result[0]["decision"]["checks"]
        },
        retain_candidate=all(z["decision"]["all_pass"] for z in result),
        promotion=False,
        holdout=False,
    )
    save(work / "comparison.json", report)
    items = {f: work / f for f in ["plan.json", "plan-receipt.json", "comparison.json"]}
    for s in CFG["seeds"]:
        folder = work / f"seed-{s}"
        for p in [
            folder / "learning.json",
            folder / "complete.json",
            *folder.glob("sample-*.npz"),
            *(folder / "scores").glob("*.json"),
            *(folder / "scores").glob("order-*.npz"),
            *(folder / "scores").glob("examples-*.npz"),
            folder / "scores/context.npz",
            folder / "scores/trace.npz",
        ]:
            items[str(p.relative_to(work))] = p
    review = package(work / "download/geometry-review.tar.gz", items)
    save(
        work / "complete.json",
        dict(key=digest(plan), archives=[review, *[r["export"] for r in result]]),
    )
    print("Complete", report["replicated"], "download", review, flush=True)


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
