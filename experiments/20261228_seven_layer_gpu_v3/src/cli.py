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
from . import horizon, forecast, skill, cost, charts, scaled, ladder, budget, contrast
from .frozen import restore, unchanged
from .identity import digest, CFG, ROOT, check, offline_ticks, read, save, sha, stamp
from .preflight import estimate, pilot, calibrate_raw, capacity
from .runtime import GIB, setup
from .tape import Panel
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
    if "curves" in stages:
        for f in ("curves.csv", "curves.html"):
            small["curves/" + f] = work / "curves" / f
    if "matched" in stages:
        for f in ("fixed.csv", "effects.csv", "fixed.html"):
            small["matched/" + f] = work / "matched" / f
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
        receipts[name] = package(download / f"seven-layer-v3-{name}.tar.gz", members)
        print("Verified package", receipts[name], flush=True)
    save(work / "complete.json", dict(plan=sha(work / "plan.json"), packages=receipts))
    print("Completed. Return review and its JSON only:", download, flush=True)


def formal(work, arm, net, zero, rec, panel, got, stages, key, plan):
    from .decision import assess
    from . import heldout
    from .rank import learn, load_heads
    from .trials import evaluate

    def record(part, action):
        name = arm + "/" + part
        stages.append(name)

        def checked(dest):
            result = action(dest)
            unchanged(net, zero, rec)
            return result

        return stage(work, name, key, checked)

    root = work / arm
    fit = record("fit", lambda d: learn(net, zero, panel, d))
    if fit["labels_sha256"] != plan["raw"]["labels_sha256"]:
        raise ValueError("different calibration targets")
    heads = load_heads(root / "fit/heads.npz", next(net.parameters()).device)
    for j, name in enumerate(["native", "swap1", "swap2", "swap3"]):
        record(
            name,
            lambda d, j=j: evaluate(
                net,
                zero,
                panel,
                heads,
                j,
                d,
                got["scores/native-1.npz"] if j == 0 else None,
            ),
        )

    def combine(d):
        result = assess(d, work / "references", root, fit)
        result["external"] = heldout.assess(
            root, work / "references", fit["external"]["guarded"]
        )
        return result

    historical = record("scores", combine)
    record("predict", lambda d: forecast.run(panel, root, d))
    scaled.run_sizes(panel, root, key, net, zero, record)
    return historical


def execute(work, cmd):
    from .decision import decide
    from .heldout import matching, consensus
    from .trials import references

    dev, ident = setup()
    inputs()
    panel = Panel(INPUT, offline_ticks())
    panel.design["external"], panel.candidates, panel.nuisance_distance = matching(
        panel
    )
    panel.design["horizon"] = horizon.qualify(panel)
    panel.design["training_ladder"] = ladder.qualify(panel)
    protocol = budget.prepare(panel, dev)
    panel.design["matched"] = protocol
    binding = dict(
        identity=ident, parents=PARENTS, design=panel.design, source=str(BASE)
    )
    print("Verified original panels and equal-budget libraries", flush=True)
    for h in map(str, horizon.H):
        print(
            "Horizon",
            h,
            "rows",
            {k: v["n"] for k, v in protocol["addresses"][h].items()},
            "step/examples",
            [
                (r["step"], r["examples"])
                for r in protocol["streams"]["large"][h]["marks"]
            ],
            flush=True,
        )
    plan_file = work / "plan.json"
    receipt = work / "plan-receipt.json"
    if receipt.exists():
        check(plan_file, read(receipt))
        plan = read(plan_file)
        if plan["binding"] != binding:
            raise ValueError("machine, parameters or addresses changed")
        if (work / "complete.json").exists():
            done = read(work / "complete.json")
            assert done["plan"] == sha(plan_file) and set(done["packages"]) == {
                "full",
                "review",
            }
            for ref in done["packages"].values():
                check(work / "download" / ref["name"], ref)
            print("Completed packages verified", work / "download")
            return
        if cmd == "preflight":
            for arm in CFG["arms"]:
                contents(arm, True)
            print(
                "Archives rechecked. Reusing existing preflight only.", plan["timing"]
            )
            return
    elif cmd == "run":
        raise ValueError("Run preflight first")
    reusable = sum(
        path.stat().st_size
        for path in work.glob("*/scratch/*/*.npy")
        if path.is_file() and not path.is_symlink()
    )
    free = shutil.disk_usage(work).free
    print(
        "Disk available GiB",
        round(free / GIB, 2),
        "training scratch GiB",
        round(reusable / GIB, 2),
        flush=True,
    )
    # Charge already verified outputs to the original run budget only. At least
    # 8 GiB always remains available even when large scratch shards are present.
    durable = 0
    if receipt.exists():
        key = sha(plan_file)
        for arm in CFG["arms"]:
            for part in (work / arm).glob("*/receipt.json"):
                meta = read(part)
                if meta["plan"] != key:
                    raise ValueError("unrelated output receipt")
                for name, ref in meta["files"].items():
                    file = part.parent / name
                    if (
                        Path(name).name == name
                        and not file.is_symlink()
                        and file.is_file()
                        and file.stat().st_size == ref["bytes"]
                    ):
                        durable += ref["bytes"]
    if (
        free < 8 * GIB
        or free + min(durable, 12 * GIB) + min(reusable, 12 * GIB) < 32 * GIB
    ):
        raise OSError(
            "Need 32 GiB including reusable scratch space, minimum 8 GiB free"
        )
    q, _ = panel.arrays(panel.rows["train"][:4])
    pilots = {}
    stages = []
    scores = {}

    if cmd == "preflight":
        raw = calibrate_raw(panel, dev)
        forecast_pilot = forecast.benchmark()
        print("Synthetic CPU forecast pilot", forecast_pilot, flush=True)
    else:
        key = sha(plan_file)
        w = torch.tensor(plan["raw"]["direction"], device=dev, dtype=torch.float64)
        stages.append("references")
        ref = stage(work, "references", key, lambda d: references(panel, w, d))
        if not ref["gate"]:
            publish(
                work,
                stages,
                dict(
                    status="raw_development_failed",
                    decision="unqualified",
                    holdout_open=False,
                    promotion=False,
                ),
            )
            print("Raw control failed, no model conclusion.")
            return
    for arm in CFG["arms"]:
        got = contents(arm, True)
        net, zero, rec = restore(arm, got, q, dev)
        for item in ("proof.pt", "public.pt", "start.pt"):
            del got[item]
        if cmd == "preflight":
            pilots[arm] = dict(
                **pilot(net, zero, panel, dev),
                witness=rec,
                paired_encoding_sec=cost.encoding(net, zero, panel, dev),
            )
            print("Pilot", arm, pilots[arm], flush=True)
            if arm == CFG["arms"][0]:
                stress = cost.synthetic(dev)
                print("Full-width synthetic stress", stress, flush=True)
                torch.cuda.empty_cache()
                cap = capacity(dev, net, zero, panel)
                print("Synthetic fit peak", cap, flush=True)
        else:
            if not all(
                rec[k] == plan["pilots"][arm]["witness"][k]
                for k in ("trained", "initial")
            ):
                raise ValueError("preflight fingerprint mismatch")
            scores[arm] = formal(
                work, arm, net, zero, rec, panel, got, stages, key, plan
            )
            print(arm, scores[arm]["status"], scores[arm]["background"], flush=True)
        unchanged(net, zero, rec)
        del net, zero, got
        gc.collect()
        torch.cuda.empty_cache()
    if cmd == "preflight":
        timing = estimate(panel.design, pilots, cap)
        timing["forecast_cpu"] = forecast_pilot
        timing["guarded_minutes"] += 1.35 * forecast_pilot["projected_minutes"] + 5
        cost.amend(timing, pilots, stress)
        print("Budget", timing, flush=True)
        save(
            plan_file,
            dict(binding=binding, raw=raw, pilots=pilots, capacity=cap, timing=timing),
        )
        save(receipt, stamp(plan_file))
        print(
            "Preflight passed. Peak %.2f GiB, guarded estimate %.1f minutes. No time cutoff, no development model scores."
            % (timing["measured_peak_gib"], timing["guarded_minutes"])
        )
    else:
        # Verify every model and size BEFORE constructing the first development target.
        parts = ["predict"] + ["predict_" + k for k in ladder.SIZES]
        sealed = {k: skill.submissions(work, key, k) for k in parts}
        locked = contrast.submissions(work, key, protocol)
        verdict = {}
        common_truth = None
        for part in parts:
            methods, routes = (
                (forecast.METHODS, forecast.ROUTES)
                if part == "predict"
                else (scaled.readers.METHODS, scaled.ROUTES)
            )
            scores_by_arm = {}
            for arm in CFG["arms"]:
                name = arm + "/future_scores" + part[len("predict") :]
                stages.append(name)
                report = stage(
                    work,
                    name,
                    key,
                    lambda d: skill.score(
                        panel,
                        work / arm,
                        d,
                        part,
                        methods,
                        routes,
                        part == "predict_large",
                    ),
                )
                if report["prediction_sha"] != sealed[part][arm]:
                    raise ValueError("stale forecast scores on resume")
                if common_truth is not None and report["truth"] != common_truth:
                    raise ValueError("different outcomes across sizes")
                common_truth = report["truth"]
                scores_by_arm[arm] = report
            verdict[part] = skill.consensus(scores_by_arm, work, methods, part)
        stages.append("curves")
        stage(work, "curves", key, lambda d: charts.export(work, d))
        stages.append("matched")
        audit = stage(
            work, "matched", key, lambda d: contrast.export(work, d, locked, protocol)
        )
        if audit["stamp"] != digest(locked):
            raise ValueError("stale matched report")
        assert len(stages) == len(set(stages)) == 54
        decision = decide(scores)
        decision["external"] = consensus(scores)
        from .heldout import robust_consensus

        decision["guarded_readout_and_geometry"] = robust_consensus(scores)
        decision["predictive"] = verdict["predict_large"]
        decision["matched"] = {
            "descriptive_only": True,
            "rows": audit["rows"],
            "contrasts": audit["paired_rows"],
        }
        decision["auxiliary_forecasts"] = {
            k: v for k, v in verdict.items() if k != "predict_large"
        }
        publish(
            work,
            stages,
            dict(
                status="completed",
                holdout_open=False,
                promotion=False,
                decision=decision,
                scope="Frozen parents. Mechanism only. No model selection.",
            ),
        )
        print("Frozen verdict", decision)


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
        or work in ROOT.parents
    ):
        raise ValueError("Separate output directory required")
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(work, cmd)


if __name__ == "__main__":
    main()
