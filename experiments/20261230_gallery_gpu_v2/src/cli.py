"""Frozen retrieval. The rank files are sealed before opening reference scores or labels."""

import fcntl
import os
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch
from . import blind, grade, replay, diagnostics, extension, universe
from .address import select, SCOPE
from .data import Panel
from .delivery import package
from .frozen import restore, unchanged
from .identity import CFG, ROOT, read, save, offline_ticks, check, stamp, digest
from .inference import encode_batch
from .runtime import GIB, clock, setup
from .search import rank, compute, content, price_checks, embeddings
from .storage import arrays, locked, write_arrays
from .verify import INPUT, BASE, PARENTS, contents, inputs


def tags():
    return ["price"] + [k for a in CFG["arms"] for k in (a, a + "-init")]


def validate(ranks, idx):
    assert set(ranks) == set(tags())
    n = len(idx.queries)
    for k, d in ranks.items():
        ids = d["top"]
        assert ids.shape == d["cos"].shape == (n, 5) and ids.dtype.kind in "iu"
        assert d["price"].shape == ((n if k in CFG["arms"] else 0), 5)
        assert d["eight"].shape == (n, 8) and (np.abs(d["eight"]) <= 1 + 1e-10).all()
        assert 0 <= ids.min() and ids.max() < idx.m
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        assert (idx.products[ids] != idx.products[idx.m :, None]).all()
        assert (np.abs(d["cos"]) <= 1 + 1e-10).all() and (
            np.diff(d["cos"], axis=1) <= 0
        ).all()
        assert (d["cos"][:, 0] >= d["eight"].max(1)).all()


def seal(work, plan, files):
    assert set(files) == set(tags())
    record = dict(plan=plan, files=files)
    path = work / "ranks.json"
    if path.exists():
        if read(path) != record:
            raise ValueError("ranking seal changed")
    else:
        save(path, record)
    out = {}
    for k, meta in files.items():
        f = work / k / "rank.npz"
        check(f, meta)
        out[k] = arrays(f)
    return out


def export(work, plan, report):
    dest = work / "download"
    review = {
        f: work / f
        for f in (
            "ranks.json",
            "plan.json",
            "plan-receipt.json",
            "result.json",
            "addresses.npz",
            "checks.npz",
            "extra-ranks.json",
            "supplement.json",
            "supplement.npz",
            "blind.html",
            "key.json",
        )
    }
    for name in tags():
        review[name + "/rank.npz"] = work / name / "rank.npz"
    extra = read(work / "extra-ranks.json")
    assert extra["plan"] == plan and set(extra["files"]) == set(extension.methods())
    check(work / "ranks.json", extra["main"])
    for name, meta in extra["files"].items():
        path = work / "additional" / name / "extra.npz"
        check(path, meta)
        review[f"additional/{name}/extra.npz"] = path
    for method, meta in read(work / "ranks.json")["files"].items():
        check(work / method / "rank.npz", meta)
    print(
        "Writing review and full archives, including verified vector cache.", flush=True
    )
    small = package(dest / "gallery-v2-review.tar.gz", review)
    whole = dict(review)
    with np.load(work / "addresses.npz", allow_pickle=False) as f:
        m, n = len(f["history"]), len(f["offsets"])
    for name in tags():
        for start, end in ((0, m), (m, n)):
            for i in range(start, end, CFG["chunk"]):
                path = work / name / f"part-{i:06}.npz"
                receipt = path.with_suffix(".receipt.json")
                stage = read(receipt)
                assert stage["identity"] == dict(plan=plan, arm=name, stage=path.name)
                check(path, stage["file"])
                for f in (path, receipt):
                    whole["cache/" + name + "/" + f.name] = f
    for name in [
        *read(ROOT / "release.json")["files"],
        "release.json",
        "delivery-ticks.json",
        "replay8.npz",
    ]:
        whole["code/" + name] = ROOT / name
    ident = report["device"]
    save(
        work / "publication.json",
        dict(commit=ident["commit"], release=ident["release"]),
    )
    whole["code/publication.json"] = work / "publication.json"
    full = package(dest / "gallery-v2-full.tar.gz", whole)
    save(work / "complete.json", dict(review=small, full=full, plan=plan))
    print(
        "Complete. Return",
        dest / small["name"],
        "and its .json. Keep the full archive and original parents.",
        flush=True,
    )


def completed(work, plan):
    p = work / "complete.json"
    if not p.exists():
        return False
    data = read(p)
    if data["plan"] != plan:
        raise ValueError("wrong completion")
    for key in ("review", "full"):
        meta = data[key]
        path = work / "download" / ("gallery-v2-" + key + ".tar.gz")
        assert path.name == meta["name"] and read(Path(str(path) + ".json")) == meta
        check(path, meta)
    print("Both completed packages verified", work / "download")
    return True


def finish(work, plan, ident, files, idx, panel, native, stats, panels, dev):
    assert extension.methods()[:5] == tags() and len(set(extension.methods())) == 13
    ranks = seal(work, plan, files)
    validate(ranks, idx)
    print(
        "Original five sealed. Starting additional fixed searches.",
        flush=True,
    )
    leaders = extension.extend(work, plan, ranks, panels, panel.tape, idx, dev)
    print("All independent rankings sealed. Replaying and scoring.", flush=True)
    sims = {name: {} for name in panels}
    short = {}
    for k in tags():
        # No model available at this point. A missing part must never be regenerated.
        vectors, stats_cached = embeddings(
            work / k, plan, None, panel.tape, idx, k in CFG["arms"], replay_only=True
        )
        np.testing.assert_array_equal(stats_cached, ranks[k]["price"])
        short[k] = replay.within(vectors, ranks, k, idx)
        for name, v in extension.shortlist(vectors, k, panels, leaders).items():
            sims[name][k] = v
        np.testing.assert_array_equal(sims["main"][k], short[k])
        del vectors
    for k in universe.EXTRA:
        vectors = extension.rows(work, plan, k, panel.tape, idx)
        for name, v in extension.shortlist(vectors, k, panels, leaders).items():
            sims[name][k] = v
        del vectors
    old = replay.old8(ranks, idx)
    checks = {
        a: replay.price(panel, idx, ranks[a]["price"], native[a]) for a in CFG["arms"]
    }
    print(
        "Checking interior structure, ambiguous pairs and gallery changes.", flush=True
    )
    features, calm = grade.labels(panel.tape, idx)
    report, details = grade.audit_order(idx, ranks, features, calm)
    grade.reproduce(report)
    report["five_price_neighbors"], extra = grade.restricted(
        ranks, short, calm, details["price_order"]
    )
    details.update(extra)
    result, arrays_extra = diagnostics.evaluate(
        idx, panels, leaders, sims, panel.tape, features, calm, details
    )
    result["audit_error_points"] = diagnostics.check_arithmetic(result)
    result["plan"] = plan
    result["seal"] = stamp(work / "extra-ranks.json")
    save(work / "supplement.json", result)
    write_arrays(work / "supplement.npz", arrays_extra)
    del arrays_extra
    write_arrays(work / "checks.npz", details)
    write_arrays(work / "addresses.npz", idx.address())
    cards = blind.packet(work, panel.tape, idx, ranks, calm, SCOPE)
    report.update(
        scope="reused development queries only",
        plan=plan,
        device=ident,
        addresses=idx.report(),
        archive=old,
        price_replay=checks,
        resources=stats,
        cards=cards,
    )
    save(work / "result.json", report)
    export(work, plan, report)


def models(arm, panel, dev):
    got = contents(arm, True)
    weights = {k: got[k] for k in ("proof.pt", "latest.json", "public.pt")}
    net, zero, proof = restore(arm, weights, panel.get("witness").price, dev)
    return net, zero, proof, got["scores/native-1.npz"]


def pilot(net, zero, panel, dev, idx):
    # Timing and isolation on training data only. Mock a gallery of the full size.
    witness = panel.get("witness").price
    rows = panel.rows["write"]
    rng = np.random.default_rng(20806)
    n = CFG["panel_batch"]
    ids = np.array([r[2] for r in rows])[rng.choice(len(rows), 8 * n, replace=False)]
    x = panel.tape[ids[:, None] + np.arange(512), 1:] / 1e4
    elapsed = 0
    stats = {}
    torch.cuda.reset_peak_memory_stats(dev)
    for label, model in [("trained", net), ("initial", zero)]:
        z = encode_batch(model, witness)
        mix = encode_batch(model, np.concatenate((witness, x[: n - len(z)])))[: len(z)]
        np.testing.assert_array_equal(z[:, :3], mix[:, :3])
        drift = float(
            (
                np.linalg.norm(content(z) - content(mix), axis=1)
                / np.maximum(1e-12, np.linalg.norm(content(z), axis=1))
            ).max()
        )
        if not drift <= CFG["fp32_relative"]:
            raise ValueError("batch dependence")
        enc, dec = [], []
        v = []
        for q in np.split(x, 8):
            start = clock(dev)
            state = encode_batch(model, q)
            v.append(content(state))
            enc.append(clock(dev) - start)
            if label == "trained":
                start = clock(dev)
                assert np.isfinite(price_checks(model, state, q)).all()
                dec.append(clock(dev) - start)
        t = float(np.quantile(enc, 0.9))
        d = float(np.quantile(dec, 0.9)) if dec else 0.0
        elapsed += t * (
            np.ceil(idx.m / n) + np.ceil(len(idx.queries) / n)
        ) + d * np.ceil(len(idx.queries) / n)
        # Independent scalar reference for a query including product exclusion.
        v = np.concatenate(v)
        nt = CFG["tile"]
        order = rng.integers(len(v), size=idx.m + nt)
        demo = v[order]
        products = np.r_[np.arange(idx.m) % 5, np.zeros(nt, dtype=int)]
        small = np.tile(np.arange(1, 10)[np.arange(1, 10) % 5 != 0], (nt, 1))
        start = clock(dev)
        r = rank(demo, products, small, dev)
        warm = clock(dev) - start
        u = demo.astype("f8")
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        answer = u[: idx.m] @ u[idx.m]
        answer[products[: idx.m] == 0] = -np.inf
        np.testing.assert_allclose(
            r["cos"][0], np.sort(answer)[-5:][::-1], rtol=0, atol=1e-10
        )
        # Time several tiles to amortize vector normalization and host transfers.
        extra = 8 * nt
        vv = v[rng.integers(len(v), size=idx.m + extra)]
        pp = np.r_[products[: idx.m], np.zeros(extra, dtype=int)]
        start = clock(dev)
        rank(vv, pp, np.tile(small, (8, 1)), dev)
        tile_time = clock(dev) - start
        elapsed += tile_time * np.ceil(len(idx.queries) / extra)
        stats[label] = dict(
            encoder_p90=t,
            decoder_p90=d,
            relative=drift,
            one_tile=warm,
            eight_tiles=tile_time,
        )
        del demo, u, vv
    return dict(
        seconds=float(elapsed),
        peak_gib=torch.cuda.max_memory_reserved(dev) / GIB,
        timing=stats,
    )


def preflight(work, contract, idx, panel, dev, start):
    trials = {}
    for arm in CFG["arms"]:
        net, zero, proof, _ = models(arm, panel, dev)
        trial = pilot(net, zero, panel, dev, idx)
        unchanged(net, zero, proof)
        del net, zero
        torch.cuda.empty_cache()
        trials[arm] = dict(proof=proof, **trial)
        print(
            f"{arm} preflight {trial['seconds'] / 60:.1f} min, peak reserved {trial['peak_gib']:.2f} GiB",
            flush=True,
        )
    seconds = sum(t["seconds"] for t in trials.values())
    # Full-size 4093-wide tiles upper-budget the smaller galleries and price vectors.
    tile = max(x["eight_tiles"] for t in trials.values() for x in t["timing"].values())
    stride = CFG["tile"] * 8
    main_batches = int(np.ceil(len(idx.queries) / stride))
    later_batches = int(np.ceil(universe.SPEC["expected"]["queries"] / stride))
    extra_seconds = tile * (
        (len(universe.EXTRA) + 1) * main_batches
        + 3 * len(extension.methods()) * later_batches
    )
    minutes = (1.35 * (seconds + extra_seconds) + time.monotonic() - start + 420) / 60
    save(
        work / "plan.json",
        dict(
            contract=contract,
            pilots=trials,
            minutes=minutes,
            extra_search_seconds=extra_seconds,
        ),
    )
    save(work / "plan-receipt.json", stamp(work / "plan.json"))
    print(
        f"Preflight passed. Guarded estimate {minutes:.1f} min, no cutoff. No development ranking or training."
    )


def formal(work, plan, previous, idx, panel, dev, panels):
    start = clock(dev)
    files = {"price": compute(work / "price", plan, None, panel.tape, idx, False, dev)}
    stats = {"price_seconds": clock(dev) - start}
    native = {}
    for a in CFG["arms"]:
        net, zero, proof, native[a] = models(a, panel, dev)
        expected = previous["pilots"][a]["proof"]
        assert all(proof[k] == expected[k] for k in ("initial", "trained"))
        for tag, model in ((a, net), (a + "-init", zero)):
            start = clock(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            files[tag] = compute(
                work / tag, plan, model, panel.tape, idx, tag == a, dev
            )
            stats[tag] = dict(
                seconds=clock(dev) - start,
                peak_gib=torch.cuda.max_memory_reserved(dev) / GIB,
                proof=proof,
            )
        unchanged(net, zero, proof)
        del model, net, zero
        torch.cuda.empty_cache()
    finish(
        work,
        plan,
        previous["contract"]["device"],
        files,
        idx,
        panel,
        native,
        stats,
        panels,
        dev,
    )


@torch.no_grad()
def execute(work, cmd):
    start = time.monotonic()
    dev, ident = setup()
    inputs()
    panel = Panel(INPUT, offline_ticks())
    idx = select(panel)
    address = idx.report()
    if address != read(ROOT / "configs/addresses.json"):
        raise ValueError("addresses changed")
    print(
        "Verified",
        len(idx.queries),
        "queries,",
        idx.m,
        "history windows,",
        address["comparisons"],
        "pairs per method",
        flush=True,
    )
    panels, snap = universe.verify(idx, panel.tape)
    print("Supplemental galleries", snap["counts"], "exploratory only", flush=True)
    contract = dict(
        device=ident, parents=digest(PARENTS), addresses=address, universes=snap
    )
    receipt = work / "plan-receipt.json"
    if receipt.exists():
        previous, plan = locked(work, contract)
        if completed(work, plan):
            return
        if cmd == "preflight":
            for arm in CFG["arms"]:
                contents(arm, True)
            print("Existing locked preflight. Estimate minutes", previous["minutes"])
            return
    elif cmd != "preflight" or any(
        (work / k).exists()
        for k in tags()
        + ["complete.json", "ranks.json", "additional", "extra-ranks.json"]
    ):
        raise ValueError("Original passed preflight required")
    free = shutil.disk_usage(work).free / GIB
    saved = (
        sum(p.stat().st_size for k in tags() for p in (work / k).glob("part-*.npz"))
        / GIB
    )
    need = max(
        0.5,
        universe.SPEC["fresh_free_gib"]
        - min(universe.SPEC["maximum_resume_credit_gib"], saved),
    )
    print(f"Free {free:.2f} GiB, require {need:.2f} GiB")
    if free < need:
        raise OSError("Preserve existing data. Insufficient free disk.")
    if cmd == "preflight":
        preflight(work, contract, idx, panel, dev, start)
    else:
        formal(work, plan, previous, idx, panel, dev, panels)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("preflight", "run"):
        raise ValueError("preflight or run")
    work = Path(os.environ["BABEL_WORK"]).resolve()
    if work.name != "babel-gallery-v2":
        raise ValueError("Use the isolated babel-gallery-v2 output")
    for p in (BASE, ROOT):
        if work == p or p in work.parents or work in p.parents:
            raise ValueError("Separate output required")
    work.mkdir(parents=True, exist_ok=True)
    print("Frozen diagnostic, output", work)
    with (work / "session.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A diagnostic is already active")
        try:
            execute(work, sys.argv[1])
        except (Exception, KeyboardInterrupt) as e:
            path = work / "download" / f"interrupted-{time.time_ns()}.json"
            info = dict(
                command=sys.argv[1],
                error=type(e).__name__,
                message=str(e)[:500],
                completed_parts={
                    k: len(list((work / k).glob("part-*.receipt.json"))) for k in tags()
                },
            )
            print("Interrupted. Preserve work directory and log.", info, flush=True)
            try:
                save(path, info)
            except OSError:
                print("Could not write interruption receipt.", flush=True)
            raise


if __name__ == "__main__":
    main()
