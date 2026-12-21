"""Explicit GPU entry points. No real CPU run. Only closed market windows."""

import fcntl
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import batch
from .delivery import arrays, bundle, checkpoint, export, restore, stamp
from .evaluate import evaluate
from .guards import graph, hidden_test, witness
from .identity import CFG, check, read, save, sha
from .learner import Study
from .panel import prepare
from .parents import checked, frozen
from .probes import extract, measure_mask, transfer
from .runtime import GIB, WORKNAME, device_setup, source, sync


def save_plan(work, ident, parents, addresses, evidence, stats, synthetic=False):
    arrays(work / "addresses.npz", addresses)
    save(
        work / "plan.json",
        dict(
            protocol=CFG,
            synthetic=synthetic,
            source=ident,
            frozen={str(k): v["digest"] for k, v in parents.items()},
            data=evidence,
            addresses=stamp(work / "addresses.npz"),
            timing=stats,
        ),
    )
    save(work / "plan-receipt.json", stamp(work / "plan.json"))
    return sha(work / "plan.json")


def verify_plan(work, ident, parents, addresses, evidence):
    check(work / "plan.json", read(work / "plan-receipt.json"))
    p = read(work / "plan.json")
    check(work / "addresses.npz", p["addresses"])
    assert not p["synthetic"] and p["protocol"] == CFG and p["source"] == ident
    assert p["frozen"] == {str(k): v["digest"] for k, v in parents.items()}
    assert p["data"] == evidence
    assert p["timing"]["total_guarded"] <= CFG["guard_seconds"]
    assert [r["seed"] for r in p["timing"]["pilots"]] == CFG["seeds"]
    with np.load(work / "addresses.npz", allow_pickle=False) as z:
        assert set(z.files) == set(addresses) and all(
            np.array_equal(z[k], a) for k, a in addresses.items()
        )
    return sha(work / "plan.json")


def sample(q, seq, step):
    x, _, _, seen = batch(q, seq[step])
    return x, seen


@torch.no_grad()
def monitor(m, q, table):
    names, a = measure_mask(m, q, table)
    v = a.mean(0).T
    info = {name: row.tolist() for name, row in zip(names, v)}
    row = dict(
        step=m.step,
        monitor=info,
        train_mean_last256=np.mean(m.log[-256:], axis=0).tolist() if m.log else None,
    )
    m.curve.append(row)
    print(
        "Step",
        m.step,
        "active path/shape",
        info["active"],
        "no evidence",
        info["none"],
        "skip",
        info["abstain"],
        flush=True,
    )


def pilot(work, ident, parents, seed, panels, addr, device):
    # Train split only. Never fit or score development or calibration in the pilot.
    home = work / ("pilot-" + str(seed) + "-" + str(time.time_ns()))
    home.mkdir()
    parent = parents[seed]
    token = save_plan(home, ident, parents, addr, {}, dict(pilot=True))
    q = torch.tensor(panels["train"].q, device=device)
    seq = torch.tensor(addr[str(seed)], device=device)
    m = Study(seed, frozen(parent, device), device)
    initial = m.hashes()
    print(
        "Trainable modules",
        {
            name: sum(t.numel() for t in model.parameters())
            for name, model in m.trainable.items()
        },
        flush=True,
    )
    graph(m)
    x, mask = sample(q, seq, 0)
    tests = hidden_test(m, x[:4])
    witness(m, x, mask)
    torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    for i in range(CFG["pilot"]):
        sync(device)
        start = time.monotonic()
        m.advance(*sample(q, seq, i))
        sync(device)
        elapsed.append(time.monotonic() - start)
    m.assert_frozen()
    assert all(m.hashes()[k] != v for k, v in initial.items())
    assert hidden_test(m, x[:4]) == tests
    method = m.hashes()
    start = time.monotonic()
    measure_mask(m, q, seq[:32].flatten(0, 1))
    sec_mask = (time.monotonic() - start) * len(addr["dev_mask"]) / 512
    # Approximate full-size ridge cost with synthetic labels using training prices only.
    start = time.monotonic()
    count = len(addr["cal1"])
    t = seq.flatten(0, 1)[: count + 2048, :2].cpu().numpy()
    table = np.column_stack([t, np.arange(len(t)) % 2])
    f = extract(m, panels["train"], table, 1)
    enc = (time.monotonic() - start) / len(t)
    start = time.monotonic()
    transfer(
        {k: v[:count] for k, v in f.items()},
        np.arange(count) % 2,
        {k: v[count:] for k, v in f.items()},
    )
    dense = time.monotonic() - start
    n = sum(
        len(addr[k]) * (4 if "_" in k else 1)
        for k in addr
        if k.startswith(("cal", "dev")) and not k.endswith("mask")
    )
    # Both sides, full score, repeated monitors, export, and regression overhead.
    estimate_eval = sec_mask * 2 + enc * n + dense * 48
    folder = home / "seed"
    folder.mkdir()
    start = time.monotonic()
    checkpoint(folder, m, token)
    export(
        home,
        folder,
        home / "pilot.tar.gz",
        parent,
        m,
        sample(q, seq, m.step),
        pilot=True,
    )
    replay = time.monotonic() - start
    seconds = float(np.quantile(elapsed[8:], 0.9))
    result = dict(
        seed=seed,
        initial=initial,
        pilot_hashes=method,
        hidden_checks=2 * tests,
        sec_step=seconds,
        reserved=torch.cuda.max_memory_reserved(device) / GIB,
        score_seconds=estimate_eval,
        restore_seconds=replay,
    )
    print("Training-only pilot", result, flush=True)
    return result


def preflight(work, parents, panels, addr, evidence, device, ident, start):
    if (work / "plan-receipt.json").exists():
        verify_plan(work, ident, parents, addr, evidence)
        print("Existing plan verified. No further pilot.", flush=True)
        return
    if any(work.glob("seed-*")):
        raise ValueError("preserve existing runs and restore original plan")
    trials = [
        pilot(work, ident, parents, s, panels, addr, device) for s in CFG["seeds"]
    ]
    seconds = sum(
        r["sec_step"] * CFG["steps"] + r["score_seconds"] + r["restore_seconds"]
        for r in trials
    )
    used = time.monotonic() - start
    total = used + 1.4 * seconds + 300
    stats = dict(
        pilots=trials,
        preflight_seconds=used,
        training_and_score=seconds,
        total_guarded=total,
    )
    save(work / "estimate.json", stats)
    print(
        f"Two seeds. Formal estimate {seconds / 60:.1f} min, guarded including preflight {total / 60:.1f} min",
        flush=True,
    )
    if total > CFG["guard_seconds"]:
        raise RuntimeError("Over 120 min estimate. No plan issued.")
    save_plan(work, ident, parents, addr, evidence, stats)


def run_seed(work, parent, panels, addr, device, token, initial, pilot_hashes):
    seed = parent["seed"]
    folder = work / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    model = restore(folder, parent, device, token)
    dest = work / "download" / f"active-history-{seed}.tar.gz"
    if (folder / "replayed.json").exists():
        assert model.step == CFG["steps"]
        verify_export(folder, dest)
        return read(folder / "metrics.json")
    if not model.step:
        assert initial == model.hashes()
    q = torch.tensor(panels["train"].q, device=device)
    seq = torch.tensor(addr[str(seed)], device=device)
    cal = torch.tensor(panels["cal"].q, device=device)
    watch = torch.tensor(addr["cal_mask"][::7], device=device)
    print(
        f"Frozen A {seed} | {model.step} -> {CFG['steps']} | one shared reader, four paired routes",
        flush=True,
    )
    graph(model)
    hidden_test(model, sample(q, seq, 0)[0][:4])
    if not model.step:
        monitor(model, cal, watch)
    while model.step < CFG["steps"]:
        model.advance(*sample(q, seq, model.step))
        if model.step == CFG["pilot"]:
            assert model.hashes() == pilot_hashes
        if model.step % 64 == 0:
            print(
                seed,
                model.step,
                "losses and grad norms",
                np.array(model.log[-64:]).mean(0).round(5).tolist(),
                flush=True,
            )
        if model.step % CFG["checkpoint"] == 0:
            model.assert_frozen()
            monitor(model, cal, watch)
            checkpoint(folder, model, token)
            save(folder / "curve.json", model.curve)
    assert model.step == CFG["steps"] and [v["step"] for v in model.curve] == list(
        range(0, CFG["steps"] + 1, CFG["checkpoint"])
    )
    hidden_test(model, sample(q, seq, -1)[0][:4])
    save(folder / "curve.json", model.curve)
    sync(device)
    started = time.monotonic()
    metrics, details = evaluate(model, panels, addr)
    sync(device)
    metrics["evaluation_seconds"] = time.monotonic() - started
    metrics["prior_report_only"] = parent["prior_report_only"]
    details["training"] = np.array(model.log)
    arrays(folder / "evidence.npz", details)
    save(folder / "metrics.json", metrics)
    export(work, folder, dest, parent, model, sample(q, seq, -1))
    verify_export(folder, dest)
    return metrics


def verify_export(folder, dest):
    receipt = read(folder / "replayed.json")
    check(dest, receipt)
    assert receipt == read(Path(str(dest) + ".json"))
    import json
    import tarfile

    with tarfile.open(dest, "r:gz") as f:
        records = json.loads(f.extractfile("manifest.json").read())
        for k in ("metrics.json", "evidence.npz", "curve.json"):
            check(folder / k, records["state/" + k])


def execute(work, cmd):
    start = time.monotonic()
    device = device_setup()
    ident = source(device)
    print("Verified", ident, flush=True)
    parents = {seed: checked(seed) for seed in CFG["seeds"]}
    for p in parents.values():
        frozen(p, device)
        print(
            "Restored A only, verified integer record, bytes, grid, G and seed",
            p["seed"],
            flush=True,
        )
    if cmd == "verify":
        return
    panels, addr, evidence = prepare(work)
    free = shutil.disk_usage(work).free / GIB
    print(f"After cache {free:.2f} GiB free", flush=True)
    if free < 3:
        raise OSError("need 3 GiB free after cache")
    if cmd == "preflight":
        preflight(work, parents, panels, addr, evidence, device, ident, start)
        return
    token = verify_plan(work, ident, parents, addr, evidence)
    if (work / "complete.json").exists():
        done = read(work / "complete.json")
        assert done["token"] == token
        for r in done["packages"]:
            check(work / "download" / r["name"], r)
        print("Already complete, archives verified")
        return
    pilots = read(work / "plan.json")["timing"]["pilots"]
    metrics = [
        run_seed(
            work,
            parents[k["seed"]],
            panels,
            addr,
            device,
            token,
            k["initial"],
            k["pilot_hashes"],
        )
        for k in pilots
    ]
    decision = dict(
        token=token,
        checks=[z["checks"] for z in metrics],
        seeds=CFG["seeds"],
        mechanism_supported=all(z["checks"]["mechanism_supported"] for z in metrics),
        far_diagnostic_both_seeds=all(
            z["checks"]["wick_far_diagnostic"] for z in metrics
        ),
        promotion=False,
        holdout=False,
    )
    save(work / "decision.json", decision)
    entries = {
        k: work / k
        for k in ("plan.json", "plan-receipt.json", "decision.json", "addresses.npz")
    }
    packages = []
    for seed in CFG["seeds"]:
        folder = work / f"seed-{seed}"
        packages.append(read(folder / "replayed.json"))
        for name in ("metrics.json", "evidence.npz", "curve.json", "replayed.json"):
            entries[f"seed-{seed}/" + name] = folder / name
    packages.append(bundle(work / "download" / "active-history-review.tar.gz", entries))
    for rec in packages:
        check(work / "download" / rec["name"], rec)
    save(work / "complete.json", dict(token=token, packages=packages))
    print(
        "Development complete",
        decision,
        "Review:",
        work / "download" / packages[-1]["name"],
        flush=True,
    )


def main():
    if not __debug__ or sys.argv[1:] not in [["verify"], ["preflight"], ["run"]]:
        raise ValueError("use scripts/session.sh")
    cmd = sys.argv[1]
    work = Path(os.environ.get("BABEL_WORK", "/root/autodl-tmp/" + WORKNAME)).resolve()
    if work.name != WORKNAME:
        raise ValueError("independent work folder required")
    work.mkdir(exist_ok=True, parents=True)
    (work / "download").mkdir(exist_ok=True)
    with (work / "active.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An active history process already holds the lock.")

        def stop(*_):
            raise KeyboardInterrupt("SIGTERM")

        signal.signal(signal.SIGTERM, stop)
        try:
            execute(work, cmd)
        except BaseException as e:
            dest = work / "download" / f"interrupted-{time.time_ns()}"
            dest.mkdir()
            save(
                dest / "cause.json",
                dict(stage=cmd, kind=type(e).__name__, message=str(e)),
            )
            for p in work.glob("seed-*/latest.json"):
                folder = dest / p.parent.name
                folder.mkdir()
                shutil.copyfile(p, folder / p.name)
                file = p.parent / read(p)["file"]
                if file.is_file():
                    os.link(file, folder / file.name)
            print("Partial only. Preserve work directory and logs", dest, flush=True)
            raise


if __name__ == "__main__":
    main()
