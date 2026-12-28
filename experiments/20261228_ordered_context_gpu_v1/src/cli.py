"""Offline-only, single-process ownership, disposable pilot, immutable formal schedule."""

import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import tempfile
import numpy as np
import torch
from .identity import CFG, ROOT, check, digest, read, save, sha, stamp, offline_ticks
from .verify import BASE, INPUT, PARENTS, inputs, contents
from .runtime import setup, clock, GIB
from .frozen import restore, unchanged
from .data import Panel
from .prices import check_signals, round_trip, prices, original_prices
from .writer import Axis, standardize
from .bank import cached
from .questions import support, read_fit, answer
from .train import prepare, fit, store, exported, fair, clean
from .evaluate import all_scores, curves
from .delivery import package, unpack


def require_disk(work, minimum):
    free = shutil.disk_usage(work).free / GIB
    if free < minimum:
        raise OSError(f"{free:.1f} GiB free. Need {minimum} GiB in {work}")


def certified(path, obj):
    save(path, obj)
    save(path.with_name(path.stem + "-receipt.json"), stamp(path))


def verified(path):
    check(path, read(path.with_name(path.stem + "-receipt.json")))
    return read(path)


def base_files(work):
    files = {
        f"code/{k}": ROOT / k
        for k in [
            *read(ROOT / "release.json")["files"],
            "release.json",
            "publication.json",
            "delivery-ticks.json",
        ]
    }
    return {**files, **{k: work / k for k in ["plan.json", "plan-receipt.json"]}}


def proof(folder, ident, arm, net, records, run):
    _, m = exported(folder, device_of(net))
    before = records[:4].copy()
    price, _, z = round_trip(net, before, m)
    store(
        folder / "proof.pt",
        dict(
            before=torch.from_numpy(before),
            price=torch.from_numpy(price),
            record=torch.from_numpy(z),
        ),
    )
    extra = (
        dict(next=run["next"], write=stamp(folder.parent / "write.npy"))
        if "next" in run
        else {}
    )
    save(
        folder / "replay.json",
        dict(parent=arm, ident=ident, adam=run["latest"]["adam"], **extra),
    )


def device_of(net):
    return next(net.parameters()).device


def new_process(folder):
    clean()
    subprocess.run(
        [sys.executable, "-B", "-m", "src.train", str(folder)], cwd=ROOT, check=True
    )


def guards(folder, net, w, z, panel, m, phase, dz=None):
    ok = np.flatnonzero(w.tick > 0)
    usable = w.take(ok)
    first = ok[np.linspace(0, len(ok) - 1, 128, dtype=int)]
    truth = w.price[first]
    origin = original_prices(net, z[first])
    weakest = int(np.abs(np.log(origin / truth)).mean((0, 2)).argmax())
    effects = check_signals(net, usable, m["trained"], weakest)
    save(folder / "signals.json", dict(weakest=weakest + 1, tests=effects))
    if not all(v["passed"] for v in effects.values()):
        failed = [k for k, v in effects.items() if not v["passed"]]
        raise ValueError(
            f"Weak signal gate failed: {failed}. See {folder}/signals.json"
        )
    price = prices(net, panel, phase, m, dz)
    save(folder / "price.json", price)
    if not all(row["passed"] for rows in price.values() for row in rows.values()):
        raise ValueError(f"Price protection failed. See {folder}/price.json")
    return dict(
        weakest=weakest + 1,
        worst_median=max(v["median"] for v in effects.values()),
        worst_drift=max(r["max_drift_bp"] for a in price.values() for r in a.values()),
    )


def pilot(work, arm, ident, net, rec, panel, key):
    seed = int(arm[:3])
    folder = work / "pilot" / arm
    dev = device_of(net)
    torch.cuda.reset_peak_memory_stats(dev)
    w = panel.get("write")
    start = clock(dev)
    z = cached(folder, "write", net, w, key)
    split = clock(dev)
    layer = Axis(4093, seed).to(dev)
    layer.initialize()
    with torch.no_grad():
        init = (*standardize(torch.from_numpy(z[:, 3:]).to(dev)), layer.matrices())
        check0 = guards(
            folder / "zero", net, w, z, panel, {"trained": init}, "preflight"
        )
    print("Untrained writer precision", arm, check0, flush=True)
    x, _, y = prepare(w, z, dev)
    start_fit = clock(dev)
    run = fit(folder / "trained", key, x, y, seed, "trained", True)
    state, m = exported(folder / "trained", dev)
    # Exercise the actual evaluation-size solve on training-only rows, never development scores.
    with torch.no_grad():
        from .writer import write_record
        from .questions import labels

        t0 = clock(dev)
        teach = w.take(slice(0, 9901))
        q = labels(teach)
        record = write_record(torch.from_numpy(z[:9901]).to(dev), m)[:, 3:]
        fit_read, stats = read_fit(record, torch.cat(list(q.values()), 1).to(dev))
        assert torch.isfinite(answer(record[:128], fit_read)).all()
        solve = clock(dev) - t0
        del q, fit_read, record
        t1 = clock(dev)
        original_prices(net, z[:128])
        decode_cost = (clock(dev) - t1) / 128
        from .prices import encode

        t2 = clock(dev)
        encode(net, w.price[:128])
        encode_cost = (clock(dev) - t2) / 128
    del x, y, state, layer
    check1 = guards(folder / "after", net, w, z, panel, {"trained": m}, "preflight")
    proof(folder / "trained", ident, arm, net, z, run)
    del m, init
    new_process(folder / "trained")
    peak = torch.cuda.max_memory_reserved(dev) / GIB
    end = clock(dev)
    step = max(v["seconds"] for v in run["history"])
    # One endpoint per arm, training-independent projections and curves. Include a second
    # signal gate, price decode, new model restore and compressed archive allowance.
    updates = step * len(CFG["write"]) * CFG["epochs"]
    evaluation = (
        encode_cost * 34000
        + decode_cost * 75000
        + solve * 45
        + (start_fit - split)
        + (end - t0)
        + 180
    )
    out = dict(
        witness=rec,
        precision=[check0, check1],
        step_seconds=step,
        peak_gib=peak,
        pilot_seconds=end - start,
        encode_sec=encode_cost,
        decode_sec=decode_cost,
        solve_sec=solve,
        solver=stats,
        update_sec=updates,
        other_sec=evaluation,
        init=run["init"],
        write=stamp(folder / "write.npy"),
    )
    print(arm, "Pilot passed", out, flush=True)
    return out


def formal(work, arm, ident, net, rec, panel, key, pilot_result):
    dev = device_of(net)
    seed = int(arm[:3])
    folder = work / "formal" / arm
    cache = work / "pilot" / arm
    check(cache / "write.npy", pilot_result["write"])
    w = panel.get("write")
    z = cached(cache, "write", net, w, key)
    x, raw, y = prepare(w, z, dev)
    plan_sha = sha(work / "plan.json")
    runs = {}
    for name in CFG["write"]:
        require_disk(work, 5)
        runs[name] = fit(
            folder / name, plan_sha, raw if name == "raw_trained" else x, y, seed, name
        )
        if runs[name]["init"] != pilot_result["init"]:
            raise ValueError("pilot reinitialization")
    fair(runs)
    del x, raw, y
    clean()
    arms = {k: exported(folder / k, dev)[1] for k in CFG["write"]}
    proof(folder / "trained", ident, arm, net, z, runs["trained"])
    new_process(folder / "trained")

    def fetch(name):
        data = panel.get(name)
        return data, cached(folder, name, net, data, digest([key, name]))

    devset, dz = fetch("dev")
    price = guards(
        folder,
        net,
        w,
        z,
        panel,
        {k: arms[k] for k in ("trained", "fixed", "shuffled")},
        "formal",
        dz,
    )
    fit_w, fz = fetch("read")
    transfer, tz = fetch("transfer")
    scores = all_scores(net, folder, fit_w, fz, devset, dz, transfer, tz, arms)
    curves(folder, fit_w, fz, devset, dz, arms, dev)
    result = dict(
        arm=arm,
        plan=plan_sha,
        price=price,
        verdict=scores["verdict"],
        parent=rec,
        training={k: v["latest"] for k, v in runs.items()},
    )
    save(folder / "result.json", result)
    return result


def archive_run(work, arm, result):
    folder = work / "formal" / arm
    out = work / "download"
    items = base_files(work)
    parent = BASE / "download" / PARENTS["arms"][arm]["export"]["name"]
    items["parent/download/" + parent.name] = parent
    for name in read(ROOT / "configs/tape.json")["files"]:
        items["parent/inputs/" + name] = INPUT / name
    check(parent, PARENTS["arms"][arm]["export"])
    for p in folder.rglob("*"):
        if (
            p.is_file()
            and p.suffix in (".pt", ".json", ".npz")
            and p.name not in ("export.json", "export-receipt.json")
        ):
            items["run/" + str(p.relative_to(folder))] = p
    require_disk(work, 12)
    archive = out / f"ordered-{arm}.tar.gz"
    print("Compressing and verifying the full run", arm, flush=True)
    ticket = package(archive, items)
    with tempfile.TemporaryDirectory(prefix="restore-", dir=work) as tmp:
        root = Path(tmp)
        unpack(archive, ticket, root)
        for name, file in items.items():
            if sha(root / name) != sha(file):
                raise ValueError("extracted copy mismatch " + name)
        print("Replaying in an empty directory", arm, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-m", "src.train", str(root / "run/trained")],
            cwd=root / "code",
            env={**os.environ, "BABEL_PARENT": str(root / "parent")},
            check=True,
        )
    certified(
        folder / "export.json", dict(result=result, receipt=ticket, clean_replay=True)
    )
    print("Full verified package", ticket, flush=True)


def review(work, results):
    verdict = {
        k: all(r["verdict"][subset][k] for r in results for subset in ("held", "seen"))
        for k in ("mechanism", "complex", "beyond_raw")
    }
    status = dict(promotion=False, holdout_open=False, results=results, **verdict)
    save(work / "summary.json", status)
    files = {k: work / k for k in ("plan.json", "plan-receipt.json", "summary.json")}
    for arm in CFG["arms"]:
        for phase in ("pilot", "formal"):
            folder = work / phase / arm
            for p in folder.rglob("*"):
                if p.is_file() and p.suffix in (".json", ".npz"):
                    files[str(p.relative_to(work))] = p
    ticket = package(work / "download/ordered-context-review.tar.gz", files)
    certified(work / "complete.json", dict(summary=status, review=ticket))
    print("Complete. Review", ticket, "Verdict", verdict, flush=True)


def execute(work, cmd):
    dev, ident = setup()
    if not (ROOT / "publication.json").is_file():
        raise ValueError("use offline package")
    inputs()
    panel = Panel(INPUT, offline_ticks())
    counts = support(panel.get("dev"))
    locked = read(ROOT / "configs/windows.json")
    if counts != locked["coverage"] or panel.spec != locked["addresses"]:
        raise ValueError("window or coverage mismatch")
    key = digest([ident, panel.spec, counts, PARENTS, CFG])
    print(
        "Verified addresses", panel.spec, "development support only", counts, flush=True
    )
    if (work / "identity.json").exists():
        if read(work / "identity.json") != key:
            raise ValueError("different work identity")
    else:
        require_disk(work, CFG["min_disk_gib"])
        save(work / "identity.json", key)
    if cmd == "preflight" and (work / "plan-receipt.json").exists():
        plan = verified(work / "plan.json")
        if plan["key"] != key:
            raise ValueError("invalid plan")
        print("Existing approved plan", plan["hours"], "h. No new training.")
        return
    if cmd == "run":
        plan = verified(work / "plan.json")
        if plan["key"] != key:
            raise ValueError("plan identity")
        if (work / "complete.json").exists() and (
            work / "complete-receipt.json"
        ).exists():
            complete = verified(work / "complete.json")
            for item in [complete["review"]] + [
                verified(work / "formal" / arm / "export.json")["receipt"]
                for arm in CFG["arms"]
            ]:
                check(work / "download" / item["name"], item)
            print("Completed archives verified. No work to repeat.")
            return
    pilots = {}
    results = []
    for arm in CFG["arms"]:
        ref = digest([key, arm])
        if cmd == "run":
            folder = work / "formal" / arm
            if (folder / "export-receipt.json").exists():
                done = verified(folder / "export.json")
                if done["result"]["plan"] != sha(work / "plan.json"):
                    raise ValueError("export from other plan")
                check(work / "download" / done["receipt"]["name"], done["receipt"])
                results.append(done["result"])
                print("Verified completed arm", arm, flush=True)
                continue
        parent = contents(arm, True)
        net, zero, rec = restore(arm, parent, panel.get("witness").price, dev)
        if cmd == "run":
            panel.native = {
                k: parent[f"scores/native-{k}.npz"] for k in ("1", "5", "15")
            }
        del parent
        if cmd == "preflight":
            pilots[arm] = pilot(work, arm, ident, net, rec, panel, ref)
        else:
            expected = plan["pilots"][arm]
            if any(rec[k] != expected["witness"][k] for k in ("trained", "initial")):
                raise ValueError("parent changed")
            results.append(formal(work, arm, ident, net, rec, panel, ref, expected))
        unchanged(net, zero, rec)
        del net, zero
        clean()
        if cmd == "run":
            archive_run(work, arm, results[-1])
    if cmd == "preflight":
        hours = (
            sum(r["update_sec"] + r["other_sec"] for r in pilots.values()) * 1.35 / 3600
        )
        certified(
            work / "plan.json",
            dict(
                key=key,
                ident=ident,
                protocol=CFG,
                support=counts,
                addresses=panel.spec,
                pilots=pilots,
                hours=hours,
            ),
        )
        print(
            f"Preflight passed. 2 seeds x 4 arms x 96 full batches. Guarded estimate {hours:.2f} h. No formal run started."
        )
    else:
        review(work, results)


def main():
    cmd = sys.argv[1]
    if cmd not in ("preflight", "run"):
        raise ValueError(cmd)
    work = Path(os.environ["BABEL_WORK"]).resolve()
    if (
        work == BASE
        or BASE in work.parents
        or work in BASE.parents
        or ROOT in work.parents
        or ROOT == work
    ):
        raise ValueError("separate output required")
    work.mkdir(parents=True, exist_ok=True)

    def terminate(*_):
        raise KeyboardInterrupt("terminated")

    signal.signal(signal.SIGTERM, terminate)
    with (work / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute(work, cmd)
        except BaseException:
            failure = work / "download" / f"interrupted-{time.time_ns()}"
            note = dict(
                cmd=cmd,
                error=traceback.format_exc(),
                latest={
                    str(p.relative_to(work)): read(p)
                    for p in work.glob("*/*/*/latest.json")
                },
            )
            save(failure / "partial.json", note)
            evidence = {"partial.json": failure / "partial.json"}
            for part in ("pilot", "formal"):
                for p in (work / part).rglob("*.json"):
                    if p.is_file():
                        evidence[str(p.relative_to(work))] = p
            package(failure / "failure-review.tar.gz", evidence)
            print("Stopped. Preserve checkpoints and logs", failure, flush=True)
            raise


if __name__ == "__main__":
    main()
