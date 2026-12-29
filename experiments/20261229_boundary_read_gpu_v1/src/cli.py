"""Only reader optimization on frozen content. Never start formal work from preflight."""

import gc
import shutil
import sys
import time

import numpy as np
import torch

from . import verify
from .batch import bind, bundle, fairness, panels, run_fit, write_csv
from .data import Panel
from .delivery import package
from .evaluate import (
    gaps,
    learning,
    linear,
    match_prior,
    old_rows,
    recovery,
    solve,
    subsets,
)
from .export import clean, export, finish
from .features import bank, features, writer
from .frozen import restore, unchanged
from .identity import CFG, ROOT, check, offline_ticks, read, save, sha, stamp
from .prices import encode, original_prices, round_trip
from .questions import Boards, decide, questions, support
from .runtime import GIB, clock, setup
from .train import attest, fit, store
from .verify import ORDER, WORK


def memory():
    gc.collect()
    torch.cuda.empty_cache()


def free(need):
    size = shutil.disk_usage(WORK).free / GIB
    if size < need:
        raise OSError(
            f"Available {size:.2f} GiB, need {need:.1f} GiB. Keep all completed work."
        )


def data(panel):
    w, d = panel.get("read"), panel.get("dev")
    expected = read(ROOT / "configs/windows.json")
    assert panel.spec == expected["addresses"] and support(d) == expected["coverage"]
    assert w.end.max() < d.start.min() and not w.held.any()
    jobs = panels(w)
    y, parts = questions(w)
    print(
        "Verified frozen addresses, training 9901, development 14110, 7 nested fits",
        flush=True,
    )
    return w, d, jobs, y, parts


def restore_price(arm, panel, device):
    return restore(arm, verify.contents(arm), panel.get("witness").price, device)


def pilot(arm, panel, w, y, parts, device):
    """All timed score paths use historical read rows only, with no saved fitted heads reused."""
    start = clock(device)
    net, zero, rec = restore_price(arm, panel, device)
    f = WORK / "pilot" / arm
    z = bank(arm, "read", net, w)
    s = clock(device)
    # Exercise all writer checks, including the fixed initialization and raw control.
    for name in ("fixed", "shuffled", "raw_trained", "trained"):
        m = writer(arm, name, device)
        v = features(name, z[:128], w.take(slice(128)), m, device)
        assert v.shape == (128, 4093)
    prefix = w.take(slice(128))
    begin = clock(device)
    coded = encode(net, prefix.price)
    np.testing.assert_array_equal(coded[:, :3], z[:128, :3])
    discrepancy = np.linalg.norm((coded - z[:128])[:, 3:], axis=1) / np.linalg.norm(
        z[:128, 3:], axis=1
    ).clip(1e-12)
    if discrepancy.max() > CFG["fp32_relative"]:
        raise ValueError("Re-encoding disagrees with the sealed cache")
    coded = z[:128]
    t = clock(device)
    old = original_prices(net, coded)
    p, rel, _ = round_trip(net, coded, m)
    drift = float(np.max(np.abs(np.log(old / p))) * 1e4)
    assert drift <= 0.01
    end = clock(device)
    x = features("trained", z, w, m, device)
    labels = torch.tensor(y.reshape(len(y), -1), device=device)
    parts = torch.from_numpy(parts).to(device)
    a = clock(device)
    coeff, _ = solve(x, labels, parts)
    b = clock(device)
    state, snaps = fit(x, labels, int(arm[:3]), [4, 8, 12, 16])
    c = clock(device)
    state["identity"] = {"pilot": True, "arm": arm}
    attest(state, x, labels, device)
    store(f / "pilot.pt", state)
    temp = f / "sample.tar.gz"
    ticket = package(temp, {"pilot.pt": f / "pilot.pt"})
    e = clock(device)
    # Release cached blocks before the second interpreter checks available memory.
    unchanged(net, zero, rec)
    del m, net, zero
    memory()
    clean(ROOT, f)
    g = clock(device)
    board = Boards(y)
    learning(
        snaps,
        state,
        x,
        x,
        board,
        board,
        dict(seen=np.arange(len(w)) % 2 == 0, held=np.arange(len(w)) % 2 == 1),
    )
    for v in linear(coeff, x).values():
        board.stats(v)
    h = clock(device)
    # Budget counts both heads in each timed update. Include input fallback, full reader
    # storage, two decodes, population statistics and clean replays. No wall deadline.
    timing = dict(
        startup=s - start,
        axes=begin - s,
        encode128=t - begin,
        decode_pair128=end - t,
        ridge=b - a,
        pair_step=(c - b) / 16,
        export_test=e - c,
        subprocess=g - e,
        metrics=h - g,
    )
    cached = verify.BASE / "formal" / arm / "dev.npy"
    hit = (
        cached.is_file() and sha(cached) == ORDER["arms"][arm]["cache"]["dev"]["sha256"]
    )
    dev_chunks = (14110 + 127) // 128
    est = (
        s
        - start
        + 5 * (begin - s)
        + dev_chunks * (end - t + (0 if hit else t - begin))
        + 56 * ((c - b) / 16 * CFG["epochs"] + 2 * (b - a) + 2 * (h - g) + 3 * (e - c))
        + g
        - e
    )
    peak = torch.cuda.max_memory_reserved(device) / GIB
    print(
        arm,
        "training-only paired step",
        round(timing["pair_step"], 4),
        "s, peak GiB",
        round(peak, 2),
        "dev cache",
        hit,
        flush=True,
    )
    return dict(
        timing=timing,
        estimate=est,
        cache=hit,
        peak=peak,
        price=rec,
        cache_reencode_max_relative=float(discrepancy.max()),
        drift_bp=drift,
        relative=rel,
        pilot_archive=ticket,
        init=state["init"],
    )


def gate(arm, panel, w, d, y, parts, dev_board, device):
    """All six old representations must reproduce every original full-panel call count."""
    net, zero, rec = restore_price(arm, panel, device)
    z = bank(arm, "read", net, w)
    h = bank(arm, "dev", net, d)
    path = WORK / "sealed" / arm
    report = {}
    for name in CFG["representations"]:
        if name in ("previous", "field"):
            continue
        m = writer(arm, name, device) if name in CFG["write"] else None
        x = features(name, z, w, m, device)
        test = features(name, h, d, m, device)
        coeff, _ = solve(
            x,
            torch.tensor(y.reshape(len(y), -1), device=device),
            torch.tensor(parts, device=device),
        )
        ridge = linear(coeff, test)["ridge"]
        report[name] = match_prior(
            dev_board.stats(ridge), old_rows(path / "mothers.npz", name, d)
        )
        if name == "trained":
            print(arm, "independent price replay from saved vectors", flush=True)
            price, saved = recovery(
                net, d, h, m, read(path / "price.json")[name]["1"], dev_board
            )
            np.testing.assert_array_equal(saved[:, 3:], test.cpu().numpy())
    unchanged(net, zero, rec)
    print(arm, "prior ridge and price checks passed", report, flush=True)
    save(
        WORK / "formal" / arm / "replication.json",
        dict(ridge=report, price=price, weights=rec),
    )
    return z, h


def formal(
    arm, w, d, z, h, jobs, y, parts, boards, dev_board, groups, dev_t, device, plan
):
    folder = WORK / "formal" / arm
    seed = int(arm[:3])
    bundle(
        folder / "panel.npz", products=d.product, blocks=d.blocks, truth=dev_t, **groups
    )
    rows = {}
    results = {}
    for name in CFG["representations"]:
        m = writer(arm, name, device) if name in CFG["write"] else None
        a = features(name, z, w, m, device)
        t = features(name, h, d, m, device)
        del m
        results[name] = []
        for job, ids in jobs.items():
            free(1)
            where = folder / name / job
            full = job == "full"
            idx = torch.tensor(ids, device=device)
            x = a if full else a.index_select(0, idx)
            target = torch.tensor(y[ids].reshape(len(ids), 192), device=device)
            part = torch.tensor(parts[ids], device=device)
            key = bind(job, ids, target, seed, plan, name)
            prior = (
                old_rows(WORK / "sealed" / arm / "mothers.npz", name, d)
                if full and name not in ("previous", "field")
                else None
            )
            print("Paired readers", arm, name, job, "n", len(ids), flush=True)
            r = run_fit(
                where, key, x, target, part, t, boards[job], dev_board, groups, prior
            )
            results[name].append(r)
            if full:
                with np.load(where / "rows.npz", allow_pickle=False) as a_rows:
                    for k in a_rows.files:
                        rows[name + "-" + k] = a_rows[k]
    check_all = fairness(results)
    write_csv(folder / "learning.csv", results)
    summary = dict(
        decision=decide(rows, d),
        fairness=check_all,
        gaps=gaps(results),
        full={k: batch[0]["end"] for k, batch in results.items()},
    )
    save(folder / "summary.json", summary)
    return summary


def execute(cmd):
    before = time.monotonic()
    parent = verify.verified()
    device, ident = setup()
    if (WORK / "complete.json").exists():
        done = read(WORK / "complete.json")
        for ref in [done["review"], *[v["ticket"] for v in done["exports"].values()]]:
            check(WORK / "download" / ref["name"], ref)
        print("Already complete", done["review"])
        return
    panel = Panel(WORK / "inputs", offline_ticks())
    w, d, jobs, y, parts = data(panel)
    p = WORK / "plan.json"
    receipt = WORK / "plan-receipt.json"
    if receipt.is_file():
        check(p, read(receipt))
        plan = read(p)
        assert (
            plan["runtime"] == ident
            and plan["parent"] == parent
            and plan["protocol"] == CFG
        )
    elif cmd == "preflight":
        free(CFG["disk"])
        overhead = time.monotonic() - before
        pilots = {}
        for arm in CFG["arms"]:
            memory()
            torch.cuda.reset_peak_memory_stats(device)
            pilots[arm] = pilot(arm, panel, w, y, parts, device)
        est = overhead + sum(r["estimate"] for r in pilots.values())
        plan = dict(
            runtime=ident,
            parent=parent,
            protocol=CFG,
            pilots=pilots,
            seconds=est,
            guarded_seconds=est * 1.4 + 300,
            peak=max(r["peak"] for r in pilots.values()),
        )
        save(p, plan)
        save(receipt, stamp(p))
    else:
        raise ValueError("Missing approved preflight receipt")
    if cmd == "preflight":
        print(
            f"Preflight passed. Peak {plan['peak']:.2f} GiB. Estimate {plan['seconds'] / 60:.1f} min, guarded {plan['guarded_seconds'] / 60:.1f} min. No development scores or formal runs."
        )
        return
    free(8 if (WORK / "formal").exists() else CFG["disk"] - 1)
    truth, _ = questions(d)
    boards = {k: Boards(y[ids]) for k, ids in jobs.items()}
    dev_board = Boards(truth)
    groups = subsets(panel, d, truth)
    print("Reference checks before new fitting", flush=True)
    banks = {}
    for arm in CFG["arms"]:
        memory()
        banks[arm] = gate(arm, panel, w, d, y, parts, dev_board, device)
    results = {}
    for arm in CFG["arms"]:
        memory()
        result = formal(
            arm,
            w,
            d,
            *banks[arm],
            jobs,
            y,
            parts,
            boards,
            dev_board,
            groups,
            truth,
            device,
            sha(p),
        )
        memory()
        free(6)
        result["export"] = export(arm)
        results[arm] = result
    finish(results)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd not in ("preflight", "run"):
        raise SystemExit(2)
    with verify.lock():
        try:
            execute(cmd)
        except (Exception, KeyboardInterrupt) as err:
            # The individual checksummed transactions remain the resume authority.
            target = WORK / "download" / f"interrupted-{time.time_ns()}.json"
            try:
                save(
                    target,
                    dict(
                        stage=cmd,
                        complete=False,
                        error=repr(err),
                        completed_receipts=[
                            str(x.relative_to(WORK))
                            for x in sorted((WORK / "formal").glob("*/*/*/done.json"))
                        ],
                    ),
                )
                print("Partial only, keep work and logs", target, flush=True)
            except OSError:
                print(
                    "Could not write interruption note. Preserve work and logs.",
                    flush=True,
                )
            raise
