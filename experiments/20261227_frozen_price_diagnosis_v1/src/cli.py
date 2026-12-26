"""Authorised preflight and resumable frozen diagnosis. Never optimize a parent."""

import fcntl
import gc
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from .delivery import package
from .design import design
from .frozen import restore, unchanged
from .identity import CFG, ROOT, check, offline_ticks, read, save, sha, stamp
from .location import LAYERS, position, repeated_candles
from .preflight import estimate, pilot, probe_pilot
from .price import prices
from .runtime import GIB, setup
from .semantic import semantic
from .tape import Data
from .verify import BASE, INPUT, PARENTS, contents, inputs


def stage(work, name, plan_key, action):
    dest = work / name
    dest.mkdir(parents=True, exist_ok=True)
    done = dest / "receipt.json"
    if done.exists():
        rec = read(done)
        if rec["plan"] != plan_key or rec["name"] != name:
            raise ValueError("stage mismatch")
        if "result.json" not in rec["files"] or any(
            Path(f).name != f for f in rec["files"]
        ):
            raise ValueError("invalid stage receipt")
        for f, h in rec["files"].items():
            check(dest / f, h)
        print("Resuming after verified stage", name, flush=True)
        return read(dest / "result.json")
    print("Starting", name, flush=True)
    t = time.monotonic()
    result = action(dest)
    save(dest / "result.json", result)
    files = {
        p.name: stamp(p)
        for p in dest.iterdir()
        if p.is_file() and not p.name.startswith(".")
    }
    save(
        done, dict(name=name, seconds=time.monotonic() - t, plan=plan_key, files=files)
    )
    print("Completed", name, "seconds", round(time.monotonic() - t, 1), flush=True)
    return result


def publish(work, stages, manifest):
    download = work / "download"
    save(work / "summary.json", manifest)
    small = {k: work / k for k in ["plan.json", "plan-receipt.json", "summary.json"]}
    for name in stages:
        done = work / name / "receipt.json"
        small[name + "/receipt.json"] = done
        small[name + "/result.json"] = work / name / "result.json"
    full = dict(small)
    for name in stages:
        for k, h in read(work / name / "receipt.json")["files"].items():
            file = work / name / k
            check(file, h)
            full[name + "/" + k] = file
    for k in [
        *read(ROOT / "release.json")["files"],
        "release.json",
        "delivery-ticks.json",
        "publication.json",
    ]:
        full["code/" + k] = ROOT / k
    receipts = {}
    for name, members in [("full", full), ("review", small)]:
        receipts[name] = package(download / f"frozen-price-{name}.tar.gz", members)
        print("Verified package", receipts[name], flush=True)
    save(work / "complete.json", dict(plan=sha(work / "plan.json"), packages=receipts))
    print("Completed. Return review and its JSON only:", download, flush=True)


def formal(work, arm, net, zero, witness, data, samples, got, stages, report):
    plan_file = work / "plan.json"

    def record(part, action):
        name = arm + "/" + part
        stages.append(name)
        result = stage(work, name, sha(plan_file), action)
        unchanged(net, zero, witness)
        return result

    report["arms"][arm] = dict(witness=witness)
    for k in CFG["periods"]:

        def study(folder, k=k):
            return dict(
                price=prices(
                    net, data, k, samples[k], got[f"scores/native-{k}.npz"], folder
                ),
                position=position(net, data, k, samples[k], folder),
                constant_input=repeated_candles(net) if k == 1 else None,
            )

        summary = record(f"price-{k}", study)
        report["arms"][arm][str(k)] = summary["price"]["gaps"]
    for part, is_four in [("natural", False), ("quartet", True)]:

        def readout(folder, is_four=is_four):
            return semantic(net, zero, data, is_four, folder)

        record(part, readout)


def execute(work, cmd):
    dev, ident = setup()
    inputs()
    data = Data(INPUT, offline_ticks())
    samples, stats = design(data)
    assert stats["identity"] == CFG["design"]
    binding = dict(identity=ident, parents=PARENTS, design=stats, source=str(BASE))
    print("Verified panels", stats, flush=True)
    plan_file = work / "plan.json"
    receipt = work / "plan-receipt.json"
    if receipt.exists():
        check(plan_file, read(receipt))
        plan = read(plan_file)
        if plan["binding"] != binding:
            raise ValueError("Plan does not match machine, weights or addresses")
    elif cmd == "run":
        raise ValueError("Run preflight first")
    if (work / "complete.json").exists():
        complete = read(work / "complete.json")
        assert complete["plan"] == sha(plan_file)
        for ref in complete["packages"].values():
            check(work / "download" / ref["name"], ref)
        print("Completed packages verified", work / "download")
        return
    if shutil.disk_usage(work).free < 3 * GIB:
        raise OSError("Require 3 GiB free")
    q, _ = data.arrays(data.full["train", 1][:4])
    pilots = {}
    stages = []
    report = dict(
        scope="Frozen mechanism diagnosis only. Holdout closed. No model selection.",
        layers=LAYERS,
        arms={},
    )
    for arm in CFG["arms"]:
        got = contents(arm, cmd == "run")
        net, zero, witness = restore(arm, got, q, dev)
        del got["public.pt"], got["proof.pt"], got["start.pt"]
        if cmd == "preflight":
            pilots[arm] = dict(
                **pilot(net, zero, data, dev, samples[1]["tick_train"]), witness=witness
            )
            print("Pilot", arm, pilots[arm], flush=True)
        else:
            assert all(
                witness[k] == plan["pilots"][arm]["witness"][k]
                for k in ("trained", "initial")
            )
            formal(work, arm, net, zero, witness, data, samples, got, stages, report)
        unchanged(net, zero, witness)
        del net, zero, got
        gc.collect()
        torch.cuda.empty_cache()
    if cmd == "preflight":
        costs = probe_pilot(dev)
        timing = estimate(stats, pilots, costs)
        if not receipt.exists():
            save(
                plan_file,
                dict(
                    binding=binding, pilots=pilots, timing=timing, probe_seconds=costs
                ),
            )
            save(receipt, stamp(plan_file))
        print(
            "Preflight passed. Peak reserved %.2f GiB, compute %.1f min, guarded estimate %.1f min. No cutoff. No diagnostic scores."
            % (
                timing["peak_gib"],
                timing["compute_minutes"],
                timing["guarded_minutes"],
            ),
            flush=True,
        )
    else:
        assert len(stages) == len(set(stages)) == 15
        publish(work, stages, report)


def main():
    (cmd,) = sys.argv[1:]
    if cmd not in ("preflight", "run"):
        raise ValueError(cmd)
    work = Path(os.environ["BABEL_WORK"]).resolve()
    if (
        work == BASE
        or BASE in work.parents
        or work in BASE.parents
        or ROOT == work
        or ROOT in work.parents
    ):
        raise ValueError("Separate output directory required")
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(work, cmd)


if __name__ == "__main__":
    main()
