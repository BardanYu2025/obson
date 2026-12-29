"""Read-only parent replay and frozen diagnostics, explicit preflight and formal phases."""

from pathlib import Path
import sys
import os
import fcntl
import gc
import time
import shutil
from functools import partial
import torch
import numpy as np
from .identity import ROOT, CFG, save, stamp, check, read, offline_ticks, digest
from .runtime import setup, clock, GIB
from .verify import inputs, contents, INPUT, BASE, PARENTS
from .inference import encode_batch, decode
from .frozen import restore, unchanged
from .panels import prepare
from .trace import observe, trace, COLS, LAYERS, reference_queries
from .effects import METRICS, EDITS, intervene
from .engine import small, study
from .interaction import perspective
from .geometry import itinerary, bank as allocate_gallery
from .stream import capture, controls, collect, segment, verify_price
from .judgement import answer_book, direct, unsigned, conclusion
from .storage import materialize, arrays, locked, write_arrays
from .scoring import natural, mechanism, compare, summary
from .delivery import package


def product_list(panel):
    return np.unique([r[0] for r in panel.rows["dev"]])


def pilot(work, arm, net, zero, panel, cells, dev, roster):
    torch.cuda.reset_peak_memory_stats(dev)
    pair, later = cells["96H"]
    a, b = small(pair, CFG["trace_batch"]), small(later, CFG["trace_batch"])
    products = product_list(panel)
    assert len(np.unique(a.product)) >= 2
    views = a.inputs(panel.tape, np.arange(a.count))
    z, metric, err = observe(net, views, a.loc[: a.count])
    ref = (
        encode_batch(net, views.reshape(-1, 512, 4))
        .reshape(4, a.count, 4096)
        .transpose(1, 0, 2)
    )
    if not np.array_equal(z, ref):
        raise ValueError("observer changed saved record")
    # Independent byte reload and round trip before any development comparison.
    data = study(
        panel.tape,
        a,
        b,
        net,
        zero,
        products,
        probe=True,
        probe_pairs=perspective(panel, b),
    )
    temp = work / "pilot" / f"{arm}.npz"
    write_arrays(temp, dict(z=z))
    back = arrays(temp)["z"]
    assert np.array_equal(back, z)
    np.testing.assert_array_equal(decode(net, back[:, 0]), decode(net, ref[:, 0]))
    ix = np.arange(CFG["trace_batch"])
    start = clock(dev)
    for _ in range(2):
        for model in (net, zero):
            trace(model, panel.tape, pair, ix)
    elapsed = (clock(dev) - start) / (2 * len(ix))
    refs = {k: v for k, v in data.items() if k.startswith("ref_")}
    donors, meta, _ = trace(net, panel.tape, a)
    trained, *_ = trace(net, panel.tape, b)
    start = clock(dev)
    intervene(
        net,
        panel.tape,
        b,
        trained,
        reference_queries(donors[:, :, 3:], a, meta[:, -1, 6]),
        a.product[: a.count],
        probe=True,
    )
    dose = (clock(dev) - start) / min(b.count, 2)
    # Exercise disjoint, address-only cross-product retrieval on training data.
    sample = panel.get("read").take(np.arange(16))
    train = panel.get("write")
    assert train.end.max() < sample.start.min()
    local, _ = allocate_gallery(
        dict(calendar=(train.product, train.start, train.end)),
        dict(calendar=(sample.product, sample.start, sample.end)),
    )
    selected, local = np.unique(local, return_inverse=True)
    local = local.reshape(len(sample), 8)
    trial = train.price[selected]
    del train
    isolation = {}
    for tag, model in (("trained", net), ("initial", zero)):
        # Same witness in different batches. No other example may supply context.
        witness = panel.get("witness").price
        z, h = capture(model, witness)
        mixed, h_mix = capture(
            model, np.concatenate((witness, views[0], sample.price[:8]))
        )
        np.testing.assert_array_equal(z[:, :3], mixed[:4, :3])

        def discrepancy(a, b):
            return float(
                (
                    torch.linalg.vector_norm((a - b[:4]).double(), dim=1)
                    / torch.linalg.vector_norm(a.double(), dim=1).clamp_min(1e-12)
                ).max()
            )

        isolation[tag] = [
            discrepancy(torch.from_numpy(z[:, 3:]), torch.from_numpy(mixed[:, 3:])),
            discrepancy(h, h_mix),
        ]
        if max(isolation[tag]) > CFG["fp32_relative"]:
            raise ValueError("state depends on unrelated batch members")
    allrefs = {k: dict(refs, products=products) for k in cells}
    # Hold the largest anticipated FP32 hidden block in reserve during pilot.
    # No actual development query is read here.
    reserve = torch.empty((max(roster["loads"]), 512 * 512), device=dev)
    timer = {}
    s = segment(
        net,
        zero,
        trial,
        sample,
        local,
        allrefs,
        {k: (x.span, x.side) for k, (x, y) in cells.items()},
        timing=timer,
    )
    assert all(
        np.isfinite(s[k]).all()
        for k in ("sim_trained", "sim_initial", "sim_hidden", "sim_hidden_initial")
    )
    del reserve
    each = timer["query"] / len(sample)
    gallery_rate = timer["gallery"] / len(trial)
    seconds = (
        sum(len(p.idx) for pairset in cells.values() for p in pairset) * elapsed
        + len(cells) * CFG["intervention_pairs"] * dose
        + len(panel.rows["dev"]) * each
        + sum(roster["loads"]) * gallery_rate
    )
    peak = torch.cuda.max_memory_reserved(dev) / GIB
    print(
        f"{arm} preflight. Peak reserved {peak:.2f} GiB, estimated numerical work {seconds / 60:.1f} min",
        flush=True,
    )
    return dict(
        seconds=seconds,
        peak=peak,
        trace=elapsed,
        edits=dose,
        scoring=each,
        gallery_per_window=gallery_rate,
        linear_error=float(err.max()),
        batch_drift=isolation,
    )


def measure(folder, plan, net, zero, panel, cells):
    bank = {}
    products = product_list(panel)
    for k, (a, b) in cells.items():
        print(folder.name, "frozen switches", k, a.count, b.count, flush=True)
        path = folder / f"trace-{k}.npz"
        materialize(
            path,
            plan,
            lambda: study(
                panel.tape, a, b, net, zero, products, probe_pairs=perspective(panel, b)
            ),
        )
        with np.load(path, allow_pickle=False) as f:
            bank[k] = {
                key: f[key]
                for key in f.files
                if key.startswith("ref_") or key == "products"
            }
    return bank


def grade(folder, w, cells, scores, main):
    result = dict(
        cells={},
        price={
            k.removeprefix("price_"): summary(v)
            for k, v in scores.items()
            if k.startswith("price_")
        },
    )
    cases = []
    detail = dict(products=w.product, blocks=w.blocks, start=w.start, end=w.end)
    for k, (a, b) in cells.items():
        panel = {
            name[len(k) + 1 :]: val
            for name, val in scores.items()
            if name.startswith(k + "_")
        }
        report, labels, case = natural(w, a.span, a.side, panel)
        cases.append(case)
        detail.update({k + "_" + name: val for name, val in labels.items()})
        raw = arrays(folder / f"trace-{k}.npz")
        m = mechanism(raw)
        m["unsigned"] = unsigned(raw)
        result["cells"][k] = dict(retrieval=report, trace=m)
    result["natural"] = compare(cases, w.blocks)
    pairs = np.array(
        [
            [x["trace"]["selectivity"][k]["mean"] for k in ("trained", "advantage")]
            for x in result["cells"].values()
        ]
    )
    result["selectivity"] = dict(
        trained=float(pairs[:, 0].mean()),
        advantage=float(pairs[:, 1].mean()),
        consistent=bool((pairs > 0).all()),
    )
    result["primary"] = main
    return result, detail


def eligible(cells):
    return all(
        p.stats["balanced"] and p.stats["supported"] for v in cells.values() for p in v
    )


def finish(work, plan, meta, panel, cells, logs, native, ids, group):
    # All three signatures have been saved, then load scores, then compute any answers.
    record = read(work / "score-seal.json")
    if (
        record["scores"] != logs
        or record["plan"] != plan
        or set(logs) != set(CFG["arms"])
    ):
        raise ValueError("incomplete score seal")
    for arm in CFG["arms"]:
        check(work / arm / "all-scores.npz", logs[arm])
        for k in cells:
            path = work / arm / f"trace-{k}.npz"
            check(path, record["traces"][arm][k])
    ctrl = work / "controls.npz"
    check(ctrl, record["controls"])
    w = panel.get("dev")
    replays = {
        arm: verify_price(panel, w, arrays(work / arm / "all-scores.npz"), native[arm])
        for arm in CFG["arms"]
    }
    book, screen, labels = answer_book(panel.get("write"), w, arrays(ctrl), ids, group)
    write_arrays(work / "geometry-labels.npz", labels)
    report = dict(
        scope="Freezing only. Development mechanism evidence, no promotion or prediction.",
        design=meta["design"],
        gallery=meta["gallery"],
        instrument=screen,
        layers=LAYERS,
        fields=COLS,
        edits=EDITS,
        effect_fields=METRICS,
        arms={},
    )
    detail = None
    files = {}
    for arm in CFG["arms"]:
        folder = work / arm
        path = folder / "all-scores.npz"
        check(path, logs[arm])
        scores = arrays(path)
        proof = replays[arm]
        result, other = grade(folder, w, cells, scores, arm != "873-B")
        if detail is not None:
            assert all(np.array_equal(detail[k], other[k]) for k in other)
        detail = other
        result["price_replay"] = proof
        result["direct"] = direct(book, scores, screen["passed"])
        report["arms"][arm] = result
        files[arm + "/all-scores.npz"] = path
    report["matching_ok"] = eligible(cells)
    report["direct_replication"] = all(
        report["arms"][arm]["natural"]["passed"] for arm in ("873-A", "874-A")
    )
    report["selectivity_replication"] = all(
        report["arms"][arm]["selectivity"]["consistent"] for arm in ("873-A", "874-A")
    )
    report["legacy_decision"] = (
        "limited_natural_transfer"
        if report["direct_replication"]
        and report["matching_ok"]
        and report["selectivity_replication"]
        else "no_joint_claim"
    )
    report["decision"] = conclusion(screen, report["arms"])
    for arm, res in report["arms"].items():
        direct_scores = res["direct"]
        print(
            arm,
            "direct",
            direct_scores["outcome"],
            {k: round(v["mean"], 6) for k, v in direct_scores["scores"].items()},
            flush=True,
        )
    save(work / "result.json", report)
    for key, phase in (("gallery", "write"), ("query", "dev")):
        rows = panel.rows[phase]
        offset = np.asarray([r[2] for r in rows])
        detail[key + "_offset"] = offset
        detail[key + "_product"] = np.asarray([r[0] for r in rows])
        detail[key + "_contract"] = np.asarray([r[1] for r in rows])
        detail[key + "_end"] = panel.tape[offset + 511, 0]
    write_arrays(work / "addresses.npz", detail)
    for name in (
        "plan.json",
        "plan-receipt.json",
        "result.json",
        "addresses.npz",
        "controls.npz",
        "geometry-labels.npz",
        "score-seal.json",
    ):
        files[name] = work / name
    for arm in CFG["arms"]:
        for k in cells:
            p = work / arm / f"trace-{k}.npz"
            check(p, read(p.with_suffix(".receipt.json"))["file"])
            # Review contains all numeric diagnostics; reference matrices stay in full.
            subset = work / "compact" / arm / p.name
            write_arrays(
                subset, {u: v for u, v in arrays(p).items() if not u.startswith("ref_")}
            )
            files[arm + "/" + p.name] = subset
    dest = work / "download"
    dest.mkdir(exist_ok=True)
    review = package(dest / "geometry-transfer-v1-review.tar.gz", files)
    whole = dict(files)
    whole["controls.receipt.json"] = work / "controls.receipt.json"
    for arm in CFG["arms"]:
        for k in cells:
            p = work / arm / f"trace-{k}.npz"
            whole[arm + "/" + p.name] = p
        folder = work / arm
        expected = [
            folder / f"scores-{i:05d}.npz"
            for i in range(len(meta["gallery"]["counts"]))
        ]
        for p in [
            *expected,
            folder / "all-scores.npz",
            *[folder / f"trace-{k}.npz" for k in cells],
        ]:
            receipt = p.with_suffix(".receipt.json")
            meta_file = read(receipt)
            if meta_file["identity"] != dict(plan=plan, arm=arm, stage=p.name):
                raise ValueError("wrong receipt for export")
            check(p, meta_file["file"])
            whole[arm + "/" + receipt.name] = receipt
            whole[arm + "/" + p.name] = p
    for name in [
        *read(ROOT / "release.json")["files"],
        "release.json",
        "delivery-ticks.json",
    ]:
        whole["code/" + name] = ROOT / name
    save(
        work / "publication.json",
        dict(release=meta["device"]["release"], commit=meta["device"]["commit"]),
    )
    whole["code/publication.json"] = work / "publication.json"
    full = package(dest / "geometry-transfer-v1-full.tar.gz", whole)
    save(
        work / "complete.json",
        dict(
            plan=plan,
            review=review,
            full=full,
            legacy_decision=report["legacy_decision"],
            decision=report["decision"],
        ),
    )
    print(
        "Complete",
        report["decision"],
        "legacy",
        report["legacy_decision"],
        dest / review["name"],
        flush=True,
    )


@torch.no_grad()
def execute(work, cmd):
    start = time.monotonic()
    dev, ident = setup()
    inputs()
    panel, cells, design = prepare(INPUT, offline_ticks())
    fixed = read(ROOT / "configs/design.json")
    if set(design["cells"]) != set(fixed["cells"]):
        raise ValueError("missing cell")
    for k, pair in design["cells"].items():
        if any(
            v["address"] != x["address"]
            for v, x in zip(pair, fixed["cells"][k], strict=True)
        ):
            raise ValueError("Mismatch in training matches")
    ids, group, roster = itinerary(panel)
    if roster != read(ROOT / "configs/gallery.json"):
        raise ValueError("gallery schedule changed")
    print(
        "Fixed cross-product gallery, queries",
        len(ids),
        "comparisons",
        len(ids) * 28,
        "effective blocks",
        roster["effective"],
        flush=True,
    )
    contract = dict(
        device=ident, parents=digest(PARENTS), design=design, gallery=roster
    )
    receipt = work / "plan-receipt.json"
    if not receipt.exists() and any(
        (work / k).exists()
        for k in ("complete.json", "controls.npz", "score-seal.json")
    ):
        raise ValueError("Missing original plan receipt")
    if receipt.exists():
        previous, plan = locked(work, contract)
        if cmd == "preflight":
            for arm in CFG["arms"]:
                contents(arm, True)
            print(
                "Existing locked preflight. Guarded estimate min", previous["minutes"]
            )
            return
        if (work / "complete.json").exists():
            done = read(work / "complete.json")
            assert done["plan"] == plan
            for key in ["review", "full"]:
                if read(work / "download" / (done[key]["name"] + ".json")) != done[key]:
                    raise ValueError("Package receipt mismatch")
                check(work / "download" / done[key]["name"], done[key])
            print("Already complete. Both packages verified.")
            return
    elif cmd != "preflight":
        raise ValueError("Preflight required")
    elif any((work / arm).exists() for arm in CFG["arms"]):
        raise ValueError("Missing original plan receipt")
    free = shutil.disk_usage(work).free / GIB
    print(f"Free {free:.2f} GiB. No parent or market copies.")
    if free < CFG["required_free_gib"]:
        raise OSError("Preserve existing data. Need 2 GiB free.")
    native = {}
    if cmd == "run":
        early, w = panel.get("write"), panel.get("dev")
        print(
            "Preparing all seven price-only comparisons before judging any questions",
            flush=True,
        )
        control_stamp = materialize(
            work / "controls.npz", plan, partial(controls, early, w, ids, group)
        )
    q = panel.get("witness").price
    pilots = {}
    logs = {}
    for arm in CFG["arms"]:
        got = contents(arm, True)
        # The scoring archives cannot enter the network loader.
        weights = {
            k: got[k]
            for k in ("proof.pt", "public.pt", "start.pt", "latest.json")
            if k in got
        }
        net, zero, proof = restore(arm, weights, q, dev)
        del weights
        if cmd == "run":
            native[arm] = got["scores/native-1.npz"]
        del got
        if cmd == "preflight":
            pilots[arm] = dict(
                proof=proof, **pilot(work, arm, net, zero, panel, cells, dev, roster)
            )
        else:
            assert proof == previous["pilots"][arm]["proof"]
            folder = work / arm
            bank = measure(folder, plan, net, zero, panel, cells)
            path = folder / "all-scores.npz"
            logs[arm] = materialize(
                path,
                plan,
                partial(
                    collect, folder, plan, net, zero, bank, early, w, ids, group, cells
                ),
            )
            del bank
        unchanged(net, zero, proof)
        del net, zero
        gc.collect()
        torch.cuda.empty_cache()
    if cmd == "preflight":
        mins = (
            1.35 * sum(v["seconds"] for v in pilots.values())
            + time.monotonic()
            - start
            + 180
        ) / 60
        save(work / "plan.json", dict(contract=contract, pilots=pilots, minutes=mins))
        save(receipt, stamp(work / "plan.json"))
        print(
            f"Preflight passed. Guarded estimate {mins:.1f} min. No cutoff. No parameter updates or development scores."
        )
        return
    seal = work / "score-seal.json"
    traces = {
        arm: {k: read(work / arm / f"trace-{k}.receipt.json")["file"] for k in cells}
        for arm in CFG["arms"]
    }
    record = dict(plan=plan, scores=logs, controls=control_stamp, traces=traces)
    if seal.exists():
        if read(seal) != record:
            raise ValueError("Score seal changed")
    else:
        save(seal, record)
    print(
        "All three arms and price controls sealed. Opening nine audit questions.",
        flush=True,
    )
    del early, w
    finish(work, plan, contract, panel, cells, logs, native, ids, group)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("preflight", "run"):
        raise ValueError("preflight or run")
    work = Path(os.environ["BABEL_WORK"]).resolve()
    if work.name != "babel-geometry-transfer-v1":
        raise ValueError("Use the isolated babel-geometry-transfer-v1 output")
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
        execute(work, sys.argv[1])


if __name__ == "__main__":
    main()
