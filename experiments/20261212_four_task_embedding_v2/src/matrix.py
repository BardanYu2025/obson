"""Resume the interrupted seed, then apply the original two-seed gates."""

import gc
import json
import tarfile

import torch

from .common import DESIGN, EVALUATION, ROOT, atomic, save_json, sha
from .continuation import read
from .evaluate import full_ranges, primary_verdict, shared_scope
from .package import export, review_package
from .runtime import train


def combined_review(work, decision, split="development"):
    dest = work / "download"
    published_decision = dest / (
        "confirmation.json" if split == "final" else "development-decision.json"
    )
    if decision != published_decision:
        source = decision.read_bytes()
        if published_decision.exists() and published_decision.read_bytes() != source:
            raise ValueError("Published matrix decision changed")
        if not published_decision.exists():
            with atomic(published_decision) as tmp:
                tmp.write_bytes(source)
    decision = published_decision
    path = dest / (split + "-review.tar.gz")
    files = {"decision.json": decision, "release.json": ROOT / "release.json"}
    for name in (
        "continuation.json",
        "plan.json",
        "preflight.json",
        "wall-clock.json",
        "loss-balance.json",
        "qualification.json",
        "initialization-plan.json",
    ):
        files[name] = work / name
    arms = DESIGN["arms"] if split == "development" else ["local"]
    for arm in arms:
        report = work / arm / "download" / (split + "-review.tar.gz")
        files[arm + "/" + report.name] = report
        files[arm + "/" + report.name + ".json"] = report.with_name(
            report.name + ".json"
        )
        for f in sorted((work / arm / "download").glob("seed-*.tar.gz.json")):
            files[arm + "/" + f.name] = f
    receipt = path.with_name(path.name + ".json")
    hashes = {k: sha(v) for k, v in files.items()}
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["members"] != hashes or old["sha256"] != sha(path):
            raise ValueError("Published matrix review changed")
        return
    with atomic(path) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as archive:
            for name, source in files.items():
                archive.add(source, arcname=name, recursive=False)
    save_json(
        receipt,
        {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha(path),
            "members": hashes,
        },
    )
    print("Matrix review package:", path, flush=True)


def run_matrix(args, market, work, identity, device, approved):
    from .cli import score_seed, confirm

    target = identity["training_steps"]
    micro = DESIGN["resume_micro"]
    arms = {"local": work / "local"}
    identities = {"local": identity}
    ident = {k: v for k, v in identity.items() if k != "arm"}
    if args.action == "confirm":
        confirm(market, arms["local"], identity, device, approved)
        combined_review(work, arms["local"] / "download/confirmation.json", "final")
        return
    for arm, seed in DESIGN["run_order"]:
        folder = arms[arm] / f"seed-{seed}"
        pointer = read(folder / "latest.json")
        if pointer["step"] == target:
            print(
                f"Seed {seed} already at {target}, verifying completed work", flush=True
            )
        elif args.action == "run":
            train(market, arms[arm], identity, seed, micro, device)
        score_seed(market, arms[arm], identity, seed, device, "development")
        export(folder, arms[arm] / "download", arms[arm] / "preflight.json")
        gc.collect()
        torch.cuda.empty_cache()
    results = {}
    for arm in DESIGN["arms"]:
        runs = [
            json.loads((arms[arm] / f"seed-{s}/development/metrics.json").read_text())
            for s in DESIGN["seeds"]
        ]
        scope = shared_scope(runs)
        verdict = {
            "identity": identities[arm],
            "scope": scope,
            "seeds": DESIGN["seeds"],
            "steps": target,
            "primary_one_minute_65_to_256": primary_verdict(runs),
            "all_eligible_distance_bands": full_ranges(scope),
            "confirmable_scope": {
                p: v
                for p, v in scope.items()
                if int(p) in approved["confirmable_periods"]
            },
            "turn_deadband_log_bp": EVALUATION["turn_deadband_log_bp"],
            "final_scored": False,
            "automatic_extension": False,
        }
        dest = arms[arm] / "download/development-decision.json"
        save_json(dest, verdict)
        review_package(arms[arm], "development", dest)
        results[arm] = verdict
    decision = {
        "identity": ident,
        "arms": results,
        "tasks_every_update": [
            "reconstruction",
            "difference",
            "similarity",
            "masked_reconstruction",
        ],
        "comparison": "absolute reconstruction gates; no claim of isolated auxiliary-task benefit",
        "continuation": read(work / "continuation.json"),
        "candidate": "local",
        "automatic_extension": False,
    }
    path = work / "download/development-decision.json"
    save_json(path, decision)
    combined_review(work, path)
    print("Development complete; local scope:", results["local"]["scope"], flush=True)
    if (
        args.action == "run"
        and args.confirm_if_qualified
        and results["local"]["confirmable_scope"]
    ):
        confirm(market, arms["local"], identities["local"], device, approved)
        combined_review(work, arms["local"] / "download/confirmation.json", "final")
