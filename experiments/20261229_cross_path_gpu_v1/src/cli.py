"""Two independent seeds. No formal optimizer inherits preflight state."""

import gc
import shutil
import sys
import time
import torch
import numpy as np
from .verify import WORK, lock, verified, contents
from .identity import (
    CFG,
    ROOT,
    read,
    save,
    check,
    stamp,
    digest,
    offline_ticks,
    atomic,
    sha,
)
from .data import Panel
from .frozen import restore, unchanged, fingerprint
from .bank import old, Bank, moments, encode_queries, raw
from .questions import schedule, board, support, coordinates, kernel, TEST, TRAIN
from .prices import encode, prepare_signals, guards
from .runtime import setup, clock, GIB
from .train import fresh, checkpoint, update, states, fit, TOTAL
from .evaluate import evaluate, scores
from .export import publish, finish, witness, clean


def free(need):
    n = shutil.disk_usage(WORK).free / GIB
    if n < need:
        raise OSError(
            f"{n:.2f} GiB free, need {need} GiB. Preserve checkpoints and rerun."
        )
    return n


def qualify():
    panel = Panel(WORK / "inputs", offline_ticks())
    assert panel.spec == read(ROOT / "configs/windows.json")
    w, r, d = [panel.get(k) for k in ("write", "read", "dev")]
    assert (
        not w.held.any()
        and not r.held.any()
        and w.end.max() < r.start.min()
        and r.end.max() < d.start.min()
    )
    assert (w.tick > 0).sum() == 2656
    boards = {}
    for name in ("support", "extra"):
        b = board(d, name == "extra")
        cov = support(b)
        assert cov == read(ROOT / "configs" / (name + ".json"))
        print(
            name,
            "same-direction order counts",
            [[a["n"] for a in cov["order_" + s]["same"]] for s in ("seen", "held")],
            flush=True,
        )
        boards[name] = b
    return panel, boards


def records(folder, net, w, identity):
    p = folder / "train.npy"
    r = folder / "train.json"
    if not r.exists():
        z = encode(net, w.price)
        with atomic(p) as t:
            with t.open("wb") as f:
                np.save(f, z, allow_pickle=False)
        save(r, dict(identity=identity, **stamp(p)))
    meta = read(r)
    assert meta["identity"] == identity
    check(p, meta)
    return np.load(p, allow_pickle=False)


def context(parent, dev, panel, hardware, formal):
    data = contents(parent, formal)
    net, zero, record = restore(parent, data, panel.get("witness").price, dev)
    if formal:
        panel.native = {k: data[f"scores/native-{k}.npz"] for k in ("1", "5", "15")}
    w = panel.get("write")
    path = WORK / "cache" / parent
    z = records(
        path, net, w, digest([hardware, parent, record["trained"], panel.spec["write"]])
    )
    initial, fixed = old(parent, "fixed", dev)
    _, ordered = old(parent, "trained", dev)
    assert sum(x.numel() for x in initial.values()) == 33513484
    norms = moments(z, w, dev)
    for u, v in zip(fixed[:2], norms[0], strict=True):
        torch.testing.assert_close(u, v, rtol=1e-5, atol=1e-6)
    sequence = schedule(int(parent[:3]))
    checks = dict(
        records=sha(path / "train.npy"),
        initial=fingerprint(initial),
        norms=fingerprint(norms),
        schedule=fingerprint(torch.from_numpy(sequence)),
        parent=record["trained"],
    )
    print(
        "Verified",
        parent,
        "initial",
        checks["initial"],
        "shared schedule",
        checks["schedule"],
        flush=True,
    )
    return (
        net,
        zero,
        record,
        w,
        z,
        initial,
        fixed,
        ordered,
        norms,
        sequence,
        checks,
        data["public.pt"],
    )


def pilot(parent, dev, panel, hardware):
    torch.cuda.reset_peak_memory_stats(dev)
    start = clock(dev)
    net, zero, record, w, z, initial, fixed, ordered, norms, order, checks, public = (
        context(parent, dev, panel, hardware, False)
    )
    folder = WORK / "pilot" / parent
    print("Checking wick interventions", parent, flush=True)
    cases = prepare_signals(net, w, z)
    before = guards(folder / "before", net, cases, panel, {"joint": fixed}, "preflight")
    tic = clock(dev)
    ids = order[:4].ravel()
    short = Bank.build(net, w.price[ids], z[ids])
    elapsed = clock(dev) - tic
    # Reserve at least the complete production feature bank and curve memory during pilot.
    stress = torch.empty((len(w), 3, 6, 4093), device=dev)
    curves = torch.empty(5 * 2**30 // 4, device=dev)
    mapped = np.arange(len(ids)).reshape(order[:4].shape)
    runs = {}
    models = {"fixed": fixed, "ordered": ordered}
    extra = 0.0
    for mode in CFG["modes"]:
        m, opt = fresh(initial, dev)
        assert fingerprint(m) == checks["initial"]
        norm = norms[int(mode == "raw_joint")]
        history = []
        times = []
        for i in range(2):
            tic = clock(dev)
            history.append(
                update(
                    m, opt, norm, short.sample(mapped[i], mode == "raw_joint"), mode, i
                )
            )
            times.append(clock(dev) - tic)
        with torch.no_grad():
            models[mode] = (*norm, m.matrices())
        if mode == "joint":
            tic = clock(dev)
            checkpoint(folder / mode, checks["schedule"], m, opt, norm, history, {})
            extra = clock(dev) - tic
            sample = short.sample(mapped[2])
            tic = clock(dev)
            update(m, opt, norm, sample, mode, 2)
            times.append(clock(dev) - tic)
            trial = (sample, states(m, opt, 3))
        # Exclude first-step allocator/kernel warmup. More disposable updates
        # for timing only. Models and proof retain the exact step-two transform.
        for i in range(len(times), 5):
            tic = clock(dev)
            update(
                m, opt, norm, short.sample(mapped[i % 4], mode == "raw_joint"), mode, i
            )
            times.append(clock(dev) - tic)
        runs[mode] = dict(
            times=times, history=history, p90=float(np.quantile(times[1:], 0.9))
        )
        print(parent, mode, "seconds/update", round(runs[mode]["p90"], 3), flush=True)
        del m, opt
    # Exercise the whole retrieval path on 128 artificial triples from early training.
    tic = clock(dev)
    dummy_ids = np.arange(384).reshape(128, 3)
    diag = scores(net, w.take(slice(384)), z[:384], dummy_ids, models)
    assert diag["joint"].shape == (128, 3, 2)
    score = clock(dev) - tic
    peak = torch.cuda.max_memory_reserved(dev) / GIB
    del stress, curves
    after = guards(
        folder / "after", net, cases, panel, {"joint": models["joint"]}, "preflight"
    )
    unchanged(net, zero, record)
    witness(
        folder,
        net,
        torch.from_numpy(z[:4]).to(dev),
        hardware,
        record,
        {"joint": models["joint"]},
        trial,
    )
    with atomic(folder / "public.pt") as temp:
        temp.write_bytes(public)
    del models, net, zero, short, cases
    replay = clean(folder, folder / "public.pt")
    seconds = dict(
        steps=sum(v["p90"] for v in runs.values()) * TOTAL,
        bank=elapsed * (len(w) + 4500) / len(ids),
        scoring=score * (4286 + 2866) / 128,
        checkpoints=extra * 4 * CFG["epochs"],
        other=clock(dev) - start + 180,
    )
    print(parent, "pilot", seconds, "peak GiB", peak, flush=True)
    return dict(
        checks=checks,
        trials=runs,
        before=before,
        after=after,
        peak=peak,
        replay=replay,
        seconds=seconds,
    )


def curves(net, bank, order, panel):
    # 52 fixed sets. Last batch of later windows wraps once; no intra-step reuse.
    r = panel.get("read")
    ids = np.resize(np.random.default_rng(17119).permutation(len(r)), 52 * 192).reshape(
        52, 3, 2, 32
    )
    assert len(np.unique(ids)) == len(r) and all(len(np.unique(t)) == 192 for t in ids)
    dev = bank.x.device
    rl = torch.as_tensor(r.price, device=dev).log()
    rz = torch.from_numpy(encode(net, r.price)[:, 3:].copy()).to(dev)
    out = [dict(train=[], later_same=[], later_transfer=[]) for _ in range(2)]
    for i, ix in enumerate(ids):
        for label, spans in [("later_same", TRAIN), ("later_transfer", TEST)]:
            groups = [[], []]
            t = []
            for n, (a, b) in zip(spans, ix, strict=True):
                x, y = rl[a], rl[b]
                t.append(kernel(coordinates(x, n), coordinates(y, n)))
                groups[0].append(
                    torch.cat([rz[a, None], encode_queries(net, x, n), rz[b, None]], 1)
                )
                groups[1].append(
                    torch.cat(
                        [
                            raw(x.exp())[:, None],
                            encode_queries(None, x, n),
                            raw(y.exp())[:, None],
                        ],
                        1,
                    )
                )
            target = torch.stack(t)
            for k, group in enumerate(groups):
                out[k][label].append((torch.stack(group), target))
        for k in range(2):
            out[k]["train"].append(bank.sample(order[i], bool(k)))
    return out


def formal(parent, dev, panel, boards, plan):
    folder = WORK / "formal" / parent
    if (folder / "result.json").exists():
        assert read(folder / "result.json")["plan"] == stamp(WORK / "plan.json")
        if (folder / "export.json").exists():
            meta = read(folder / "export.json")["archive"]
            check(WORK / "download" / meta["name"], meta)
        if not (folder / "export.json").exists():
            publish(parent)
        return
    hardware = plan["hardware"]
    net, zero, record, w, z, initial, fixed, ordered, norms, order, checks, _ = context(
        parent, dev, panel, hardware, True
    )
    assert plan["pilots"][parent]["checks"] == checks
    # Use identical 16-example encoder batches for the pilot and formal prefix.
    # Restore logical mother IDs when addressing the full permutation.
    prefix = order[: CFG["steps_per_epoch"]].ravel()
    perm = np.concatenate((prefix, np.setdiff1d(np.arange(len(w)), prefix)))
    aligned = np.argsort(perm)[order]
    assert np.array_equal(perm[aligned], order) and np.array_equal(
        aligned[:4].ravel(), np.arange(768)
    )
    bank = Bank.build(net, w.price[perm], z[perm])
    order = aligned
    print("Preparing fixed training and later time curves", parent, flush=True)
    panels = curves(net, bank, order, panel)
    mapping = {}
    for mode in CFG["modes"]:
        identity = digest([stamp(WORK / "plan.json"), parent, checks, mode])
        ix = int(mode == "raw_joint")
        mapping[mode] = fit(
            folder / mode,
            identity,
            mode,
            bank,
            order,
            initial,
            norms[ix],
            panels[ix],
            plan["pilots"][parent]["trials"][mode]["history"],
        )
        unchanged(net, zero, record)
    for name in CFG["modes"]:
        info = read(folder / name / "training.json")
        assert info["start"] == checks["initial"] and info["latest"]["step"] == TOTAL
        assert info["latest"]["norm"] == fingerprint(norms[int(name == "raw_joint")])
        # The same training panel, permuted only within the frozen bank for pilot timing.
        np.testing.assert_allclose(
            np.asarray(info["history"])[:2, :8],
            np.asarray(plan["pilots"][parent]["trials"][name]["history"])[:, :8],
            rtol=1e-5,
            atol=1e-6,
        )
    del bank, panels
    print("Checking wick interventions", parent, flush=True)
    cases = prepare_signals(net, w, z)
    d = panel.get("dev")
    dz = encode(net, d.price)
    protection = guards(
        folder,
        net,
        cases,
        panel,
        {k: v for k, v in mapping.items() if k != "raw_joint"},
        "formal",
        dz,
    )
    result = evaluate(
        net, d, dz, boards, dict(**mapping, fixed=fixed, ordered=ordered), folder
    )
    unchanged(net, zero, record)
    witness(folder, net, torch.from_numpy(z[:4]).to(dev), hardware, record, mapping)
    save(
        folder / "result.json",
        dict(
            parent=parent,
            checks=checks,
            protection=protection,
            result=result,
            plan=stamp(WORK / "plan.json"),
        ),
    )
    del net, zero, fixed, ordered, mapping
    publish(parent)


def execute(cmd):
    source = verified(False)
    planfile = WORK / "plan.json"
    receipt = WORK / "plan-receipt.json"
    if (WORK / "complete.json").exists():
        check(
            WORK / "download" / "cross-path-v1-review.tar.gz",
            read(WORK / "complete.json")["review"],
        )
        print("Already completed. No update.")
        return
    dev, hardware = setup()
    print("Available GiB after verification", free(4), flush=True)
    panel, boards = qualify()
    if receipt.exists():
        check(planfile, read(receipt))
        plan = read(planfile)
        assert (
            plan["hardware"] == hardware
            and plan["source"] == source
            and plan["config"] == CFG
        )
    elif cmd == "preflight":
        free(CFG["disk_gib"])
        if (WORK / "formal").exists():
            raise RuntimeError("Missing approval receipt for existing run")
        pilots = {}
        for parent in CFG["arms"]:
            pilots[parent] = pilot(parent, dev, panel, hardware)
            gc.collect()
            torch.cuda.empty_cache()
        seconds = sum(sum(p["seconds"].values()) for p in pilots.values())
        plan = dict(
            hardware=hardware,
            source=source,
            config=CFG,
            pilots=pilots,
            estimate_hours=seconds / 3600,
            guarded_hours=seconds * 1.4 / 3600,
        )
        save(planfile, plan)
        save(receipt, stamp(planfile))
    else:
        raise RuntimeError("Run preflight first")
    if cmd == "preflight":
        print(
            "Preflight passed. Two parents x four arms x 3000 updates, peak %.2f GiB, estimate %.2fh, guarded %.2fh. No cutoff. No formal work started."
            % (
                max(v["peak"] for v in plan["pilots"].values()),
                plan["estimate_hours"],
                plan["guarded_hours"],
            )
        )
        return
    for parent in CFG["arms"]:
        free(6)
        formal(parent, dev, panel, boards, plan)
        gc.collect()
        torch.cuda.empty_cache()
    finish()


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("preflight", "run"):
        raise SystemExit(2)
    with lock():
        try:
            execute(sys.argv[1])
        except BaseException as e:
            save(
                WORK / "download" / ("interrupted-" + str(time.time_ns()) + ".json"),
                dict(error=repr(e), phase=sys.argv[1]),
            )
            raise


if __name__ == "__main__":
    main()
