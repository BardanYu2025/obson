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
from .frozen import restore, unchanged, fingerprint
from .data import Panel, reader_panels
from .prices import signal_examples, signal_score, round_trip, prices, original_prices
from .writer import Axis, standardize
from .bank import cached
from .questions import support, read_fit, answer
from .train import prepare, fit, store, exported, paired_runs, clean
from .evaluate import all_scores
from .diagnostics import curves, written, taught_scores
from .plots import plot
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


def prepare_signals(net, w, z):
    ok = np.flatnonzero(w.tick > 0)
    usable = w.take(ok)
    first = ok[np.linspace(0, len(ok) - 1, 128, dtype=int)]
    truth = w.price[first]
    origin = original_prices(net, z[first])
    weakest = int(np.abs(np.log(origin / truth)).mean((0, 2)).argmax())
    return weakest, signal_examples(net, usable, weakest)


def guards(folder, net, cases, panel, m, phase, dz=None):
    weakest, signals = cases
    effects = signal_score(net, signals, m["trained"])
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
    cases = prepare_signals(net, w, z)
    layer = Axis(z.shape[1] - 3, seed).to(dev)
    layer.initialize()
    with torch.no_grad():
        init = (*standardize(torch.from_numpy(z[:, 3:]).to(dev)), layer.matrices())
        check0 = guards(
            folder / "zero", net, cases, panel, {"trained": init}, "preflight"
        )
    print("Untrained writer precision", arm, check0, flush=True)
    x, raw, y = prepare(w, z, dev)
    run = fit(folder / "trained", key, x, y, seed, "trained", True)
    end_checkpoint = run["checkpoint_seconds"]
    state, m = exported(folder / "trained", dev)
    # Disposable short and control steps. Every trial begins with a clean optimizer.
    from .train import initial
    from .writer import train_step

    trials = {}
    for name in CFG["write"]:
        a, opt, u, v, _, meta = initial(
            raw if name == "raw_trained" else x, y, seed, name
        )
        t0 = clock(dev)
        item = train_step(a, opt, u, v, 1, name, CFG["short_epochs"])
        if meta["init"] != run["init"]:
            raise ValueError("pilot arms disagree at initialization")

        if name == "trained" and fingerprint(a) != run["history"][0]["after_first"]:
            raise ValueError("first short and long update mismatch")
        trials[name] = dict(seconds=clock(dev) - t0, loss=item["loss_before"])
        del a, opt, u, v
    # Time actual full and nested read widths. The only data here are write-era windows.
    with torch.no_grad():
        from .writer import write_record
        from .questions import labels

        t0 = clock(dev)
        z_train = written(x, raw, "trained", m)
        recomputed, _ = taught_scores(
            z_train,
            z_train[:128],
            y,
            y[:128],
            torch.arange(len(y), device=dev),
            {"train_check": np.ones(min(len(z_train), 128), dtype=bool)},
        )
        if not np.isclose(
            recomputed["training"]["objective"],
            run["next"]["loss_before"],
            rtol=1e-8,
            atol=1e-10,
        ):
            raise ValueError("post-update diagnostic differs from next training loss")
        same_time = clock(dev) - t0
        del z_train
        t0 = clock(dev)
        panel_ids = np.random.default_rng(4521).permutation(len(w))[
            : CFG["read_sizes"][-1]
        ]
        teach = w.take(panel_ids)
        q = labels(teach)
        record = write_record(torch.from_numpy(z[panel_ids]).to(dev), m)[:, 3:]
        label_seconds = clock(dev) - t0
        small = [
            q[k]
            for k in ("rank", "distance", *[f"board{n}" for n in CFG["transfer_spans"]])
        ]
        times = {}
        for size_id, rows, cols in [("terminal", len(record), list(q.values()))] + [
            (str(h), h, small) for h in CFG["read_sizes"]
        ]:
            t0 = clock(dev)
            fit_read, stats = read_fit(record[:rows], torch.cat(cols, 1)[:rows].to(dev))
            assert torch.isfinite(answer(record, fit_read)).all()
            times[size_id] = clock(dev) - t0
            del fit_read
        del q, small, cols, record
        t1 = clock(dev)
        original_prices(net, z[:128])
        decode_cost = (clock(dev) - t1) / 128
        from .prices import encode

        t2 = clock(dev)
        encode(net, w.price[:128])
        encode_cost = (clock(dev) - t2) / 128
    del x, raw, y, state, layer
    check1 = guards(folder / "after", net, cases, panel, {"trained": m}, "preflight")
    proof(folder / "trained", ident, arm, net, z, run)
    del m, init, cases
    new_process(folder / "trained")
    peak = torch.cuda.max_memory_reserved(dev) / GIB
    end = clock(dev)
    step = max(v["seconds"] for v in run["history"])
    budget = (CFG["epochs"] + CFG["short_epochs"]) * (len(CFG["write"]) - 1)
    updates = step * (budget + 1)
    # Rows/solves are cost allowances, never additional training examples.
    points = 3 * (len(CFG["curve"]) + len(CFG["short_curve"])) + 1
    signal_points = 2 * (len(CFG["curve"]) + len(CFG["short_curve"])) + 1
    other = dict(
        encode=encode_cost * 40000,
        decode=decode_cost * (152000 + signal_points * (2048 + 256)),
        same_task=max(step, same_time) * points,
        transfer=(points + 3)
        * (
            times[str(len(panel_ids))]
            + len(CFG["sampling"]) * sum(times[str(i)] for i in CFG["read_sizes"][:-1])
        ),
        endpoints=times["terminal"] * 44,
        targets=label_seconds * 10,
        checkpoints=(budget // CFG["every"] + points) * max(0.25, end_checkpoint),
        replay_archive_cpu=2 * (end - start) + 300,
    )
    evaluation = sum(other.values())
    out = dict(
        witness=rec,
        precision=[check0, check1],
        step_seconds=step,
        peak_gib=peak,
        pilot_seconds=end - start,
        encode_sec=encode_cost,
        decode_sec=decode_cost,
        solve_by_size_sec=times,
        trial=trials,
        estimate_components_sec=other,
        adam_updates=budget,
        diagnostic_solve_sec=same_time,
        checkpoint_sec=end_checkpoint,
        solver=stats,
        update_sec=updates,
        other_sec=evaluation,
        init=run["init"],
        first=run["history"][0]["after_first"],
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
    rows = {"raw": fingerprint(raw), "content": fingerprint(x)}
    expected_labels = fingerprint(y)
    runs = {}
    for schedule in ("long", "short"):
        jobs = {}
        for name in CFG["write"]:
            if schedule == "short" and name == "fixed":
                jobs[name] = runs["long"][name]
                continue
            require_disk(work, 5)
            print("Fitting", arm, schedule, name, flush=True)
            jobs[name] = fit(
                folder / schedule / name,
                plan_sha,
                raw if name == "raw_trained" else x,
                y,
                seed,
                name,
                schedule=schedule,
            )
            expected_input = rows["raw" if name == "raw_trained" else "content"]
            if (
                jobs[name]["rows"] != expected_input
                or jobs[name]["labels"] != expected_labels
            ):
                raise ValueError("wrong input source or target table")
            if jobs[name]["init"] != pilot_result["init"]:
                raise ValueError("pilot reinitialization")
            if (
                name == "trained"
                and jobs[name]["history"][0]["after_first"] != pilot_result["first"]
            ):
                raise ValueError("first update different from pilot")
        runs[schedule] = jobs
    paired_runs(runs["short"], runs["long"])
    save(
        folder / "fairness.json",
        dict(
            plan=plan_sha,
            checked=True,
            inputs=rows,
            original_targets=expected_labels,
            seed=seed,
            schedules={
                s: {
                    k: {a: v for a, v in r.items() if a not in ("history", "latest")}
                    for k, r in jobs.items()
                }
                for s, jobs in runs.items()
            },
        ),
    )
    del x, raw, y
    clean()
    for schedule in runs:
        f = folder / schedule / "trained"
        proof(f, ident, arm, net, z, runs[schedule]["trained"])
        new_process(f)

    def fetch(name):
        data = panel.get(name)
        return data, cached(folder, name, net, data, digest([key, name]))

    devset, dz = fetch("dev")
    fit_w, fz = fetch("read")
    transfer, tz = fetch("transfer")
    samples, proofs = reader_panels(fit_w)
    if proofs != read(ROOT / "configs/read_panels.json"):
        raise ValueError("changed reader addresses")
    cases = prepare_signals(net, w, z)
    outcomes = {}
    for schedule in runs:
        root = folder / schedule
        arms = {
            k: exported(folder / ("long" if k == "fixed" else schedule) / k, dev)[1]
            for k in CFG["write"]
        }
        for k, values in arms.items():
            if fingerprint(values[:2]) != runs[schedule][k]["norm"]:
                raise ValueError("normalization mismatch")
        price = guards(
            root,
            net,
            cases,
            panel,
            {k: arms[k] for k in ("trained", "fixed", "shuffled")},
            "formal",
            dz,
        )
        scores = all_scores(net, root, fit_w, fz, devset, dz, transfer, tz, arms)
        outcomes[schedule] = dict(
            price=price,
            verdict=scores["verdict"],
            training={k: v["latest"] for k, v in runs[schedule].items()},
        )
        del scores
    data = curves(
        folder, w, z, fit_w, fz, devset, dz, runs, arms, dev, samples, net, cases[1]
    )
    # Same score definition with the large endpoint RHS and the reduced curve RHS.
    for schedule, points in (("short", CFG["short_curve"]), ("long", CFG["curve"])):
        final = read(folder / schedule / "relations.json")
        for k in CFG["write"]:
            row = (
                data["static"]["fixed"]
                if k == "fixed"
                else data[schedule][k][str(points[-1])]
            )
            for group in ("all", "seen", "held"):
                for metric in (
                    "background_error",
                    "balanced",
                    "four",
                    "hard_positive",
                    "hard_negative",
                ):
                    if (
                        abs(row["transfer"][group][metric] - final[k][group][metric])
                        > 1e-5
                    ):
                        raise ValueError("curve/endpoint mismatch")
    plot(folder, seed, data)
    result = dict(
        arm=arm,
        plan=plan_sha,
        primary="long",
        verdict=outcomes["long"]["verdict"],
        schedules=outcomes,
        parent=rec,
        contrasts=data["contrasts"],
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
            and p.suffix in (".pt", ".json", ".npz", ".csv", ".svg")
            and p.name not in ("export.json", "export-receipt.json")
        ):
            items["run/" + str(p.relative_to(folder))] = p
    archive = out / f"ordered-v2-{arm}.tar.gz"
    needed = sum(f.stat().st_size for f in items.values()) / GIB
    require_disk(
        work,
        1
        + max(
            1.01 * needed,
            2.02 * needed - (archive.stat().st_size / GIB if archive.exists() else 0),
        ),
    )
    print("Compressing and verifying the full run", arm, flush=True)
    ticket = package(archive, items)
    with tempfile.TemporaryDirectory(prefix="restore-", dir=work) as tmp:
        root = Path(tmp)
        unpack(archive, ticket, root)
        for name, file in items.items():
            if sha(root / name) != sha(file):
                raise ValueError("extracted copy mismatch " + name)
        print("Replaying in an empty directory", arm, flush=True)
        for schedule in ("short", "long"):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "src.train",
                    str(root / "run" / schedule / "trained"),
                ],
                cwd=root / "code",
                env={**os.environ, "BABEL_PARENT": str(root / "parent")},
                check=True,
            )
    certified(
        folder / "export.json", dict(result=result, receipt=ticket, clean_replay=True)
    )
    print("Full verified package", ticket, flush=True)


def review(work, results):
    assert len(results) == len(CFG["arms"])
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
                if p.is_file() and p.suffix in (".json", ".npz", ".csv", ".svg"):
                    files[str(p.relative_to(work))] = p
    ticket = package(work / "download/ordered-context-v2-review.tar.gz", files)
    certified(work / "complete.json", dict(summary=status, review=ticket))
    print("Complete. Review", ticket, "Verdict", verdict, flush=True)


def execute(work, cmd):
    dev, ident = setup()
    if not (ROOT / "publication.json").is_file():
        raise ValueError("use offline package")
    inputs()
    panel = Panel(INPUT, offline_ticks())
    counts = support(panel.get("dev"))
    _, strata = reader_panels(panel.get("read"))
    if strata != read(ROOT / "configs/read_panels.json"):
        raise ValueError("bad reader panels")
    print("Verified nested reader samples, 31 products and 217 strata", flush=True)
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
        if not (work / "formal").exists():
            require_disk(work, CFG["min_disk_gib"] - 2)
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
                reader_panels=strata,
                pilots=pilots,
                hours=hours,
            ),
        )
        print(
            f"Both seeds. Updates {sum(p['update_sec'] for p in pilots.values()) / 3600:.2f} h, "
            f"other {sum(p['other_sec'] for p in pilots.values()) / 3600:.2f} h, "
            f"pilot peak reserved {max(p['peak_gib'] for p in pilots.values()):.2f} GiB. No cutoff."
        )
        print(
            f"Preflight passed. 2 seeds x 3 optimized arms x (96+384) plus shared fixed controls. Guarded estimate {hours:.2f} h. No formal run started."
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
                    str(p.relative_to(work)): read(p) for p in work.rglob("latest.json")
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
