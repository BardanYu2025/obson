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
from .engine import small, study, score_panel
from .storage import materialize, arrays, locked, write_arrays
from .scoring import natural, mechanism, compare, summary
from .delivery import package


def product_list(panel):
    return np.unique([r[0] for r in panel.rows["dev"]])


def pilot(work, arm, net, zero, panel, cells, dev):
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
    data = study(panel.tape, a, b, net, zero, products, probe=True)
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
    sample = panel.get("witness")
    sample = sample.take(np.tile(np.arange(len(sample)), 4))
    allrefs = {k: dict(refs, products=products) for k in cells}
    start = clock(dev)
    score_panel(
        net,
        zero,
        sample,
        allrefs,
        {k: (x.span, x.side) for k, (x, y) in cells.items()},
        witness=True,
    )
    each = (clock(dev) - start) / len(sample)
    seconds = (
        sum(len(p.idx) for pairset in cells.values() for p in pairset) * elapsed
        + len(cells) * CFG["intervention_pairs"] * dose
        + len(panel.rows["dev"]) * each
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
        linear_error=float(err.max()),
    )


def measure(folder, plan, net, zero, panel, cells):
    bank = {}
    products = product_list(panel)
    for k, (a, b) in cells.items():
        print(folder.name, "frozen switches", k, a.count, b.count, flush=True)
        path = folder / f"trace-{k}.npz"
        materialize(path, plan, lambda: study(panel.tape, a, b, net, zero, products))
        with np.load(path, allow_pickle=False) as f:
            bank[k] = {
                key: f[key]
                for key in f.files
                if key.startswith("ref_") or key == "products"
            }
    return bank


def score_all(folder, plan, net, zero, bank, w, cells):
    # Chunked resumption. Each actual candidate is encoded once per network.
    assert w.start.min() > int(np.datetime64("2022-10-01", "m").astype(int))
    dims = {k: (x.span, x.side) for k, (x, y) in cells.items()}
    chunks = []
    for i in range(0, len(w), 1024):
        end = min(i + 1024, len(w))
        print(folder.name, "natural windows", i, end, flush=True)
        path = folder / f"scores-{i:05d}.npz"
        materialize(
            path,
            plan,
            lambda: score_panel(net, zero, w.take(slice(i, end)), bank, dims),
        )
        chunks.append(arrays(path))
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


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
        m = mechanism(arrays(folder / f"trace-{k}.npz"))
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


def finish(work, plan, meta, panel, cells, logs):
    # All three signatures have been saved, then load scores, then compute any answers.
    w = panel.get("dev")
    report = dict(
        scope="Freezing only. Development mechanism evidence, no promotion or prediction.",
        design=meta["design"],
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
        result, other = grade(folder, w, cells, scores, arm != "873-B")
        if detail is not None:
            assert all(np.array_equal(detail[k], other[k]) for k in other)
        detail = other
        report["arms"][arm] = result
        files[arm + "/all-scores.npz"] = path
    report["matching_ok"] = eligible(cells)
    report["direct_replication"] = all(
        report["arms"][arm]["natural"]["passed"] for arm in ("873-A", "874-A")
    )
    report["selectivity_replication"] = all(
        report["arms"][arm]["selectivity"]["consistent"] for arm in ("873-A", "874-A")
    )
    report["decision"] = (
        "limited_natural_transfer"
        if report["direct_replication"]
        and report["matching_ok"]
        and report["selectivity_replication"]
        else "no_joint_claim"
    )
    save(work / "result.json", report)
    write_arrays(work / "addresses.npz", detail)
    for name in (
        "plan.json",
        "plan-receipt.json",
        "result.json",
        "addresses.npz",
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
    review = package(dest / "latent-v1-review.tar.gz", files)
    whole = dict(files)
    for arm in CFG["arms"]:
        for k in cells:
            p = work / arm / f"trace-{k}.npz"
            whole[arm + "/" + p.name] = p
        for p in (work / arm).glob("*.receipt.json"):
            whole[arm + "/" + p.name] = p
        for p in (work / arm).glob("scores-*.npz"):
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
    full = package(dest / "latent-v1-full.tar.gz", whole)
    save(
        work / "complete.json",
        dict(plan=plan, review=review, full=full, decision=report["decision"]),
    )
    print("Complete", report["decision"], dest / review["name"], flush=True)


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
    contract = dict(device=ident, parents=digest(PARENTS), design=design)
    receipt = work / "plan-receipt.json"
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
    q = panel.get("witness").price
    pilots = {}
    logs = {}
    for arm in CFG["arms"]:
        got = contents(arm, True)
        net, zero, proof = restore(arm, got, q, dev)
        del got
        if cmd == "preflight":
            pilots[arm] = dict(
                proof=proof, **pilot(work, arm, net, zero, panel, cells, dev)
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
                    score_all, folder, plan, net, zero, bank, panel.get("dev"), cells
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
    record = dict(plan=plan, scores=logs)
    if seal.exists():
        if read(seal) != record:
            raise ValueError("Score seal changed")
    else:
        save(seal, record)
    finish(work, plan, contract, panel, cells, logs)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("preflight", "run"):
        raise ValueError("preflight or run")
    work = Path(os.environ["BABEL_WORK"]).resolve()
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
