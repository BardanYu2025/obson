"""AutoDL entry. Preparation is deterministic CPU arithmetic; real neural operations require CUDA."""

import argparse
import errno
import fcntl
import gc
import json
import os
import time
import shutil
import tempfile
import signal
from pathlib import Path

import torch

from .common import (
    DESIGN,
    EVALUATION,
    ROOT,
    atomic,
    release,
    release_commit,
    save_json,
    sha,
)
from .data import Market, qualification
from .prices import batch
from .budget import (
    DEFAULT_WORK,
    TimeBudgetExceeded,
    bind_work,
    budget_stop,
    lock_plan,
    check_remaining_pair,
    training_steps,
)
from .probe import run_probe
from .evaluate import evaluate, shared_scope, primary_verdict, full_ranges
from .model import Learner
from .package import export, restore, review_package, witness
from .prepare import prepare
from .runtime import device_setup, preflight, read_checkpoint, train


def score_seed(market, work, identity, seed, device, split, allowed=None):
    folder = work / f"seed-{seed}"
    dest = folder / split
    done = dest / "complete.json"
    existing = read_checkpoint(folder, identity, seed)
    if existing is None or existing["step"] != training_steps(identity):
        raise ValueError("Full training checkpoint required for scoring")
    checkpoint = sha(folder / json.loads((folder / "latest.json").read_text())["file"])
    if split == "final":
        development = json.loads((folder / "development" / "complete.json").read_text())
        if development["checkpoint"] != checkpoint:
            raise ValueError(
                "Final scoring requires the checkpoint frozen at development"
            )
    if done.exists():
        rec = json.loads(done.read_text())
        if (
            rec["checkpoint"] != checkpoint
            or rec["scope"] != allowed
            or any(sha(dest / name) != h for name, h in rec["outputs"].items())
        ):
            raise ValueError("Completed score identity mismatch")
        return json.loads((dest / "metrics.json").read_text())
    net = Learner().to(device).eval()
    net.load_state_dict(existing["model"])
    del existing
    net.requires_grad_(False)
    if split == "development":
        address = market.training(1)[:1]
        x = batch(market, address, False, device)["x"]
        anchor = torch.tensor(
            [market.get(address[0], 512)["value"][0, 0]],
            dtype=torch.float64,
            device=device,
        )
        state, prices = witness(net, x, anchor)
        with atomic(folder / "witness.pt") as temp:
            torch.save(
                {"input": x.cpu(), "anchor": anchor.cpu(), "z": state, "price": prices},
                temp,
            )
    result = evaluate(market, net, device, dest, split, allowed)
    outputs = {
        f.name: sha(f)
        for f in dest.iterdir()
        if f.suffix in (".npz", ".json", ".svg") and f != done
    }
    save_json(
        done,
        {
            "checkpoint": checkpoint,
            "scope": allowed,
            "outputs": outputs,
        },
    )
    del net
    gc.collect()
    torch.cuda.empty_cache()
    return result


def reuse_prepared(source, work, approved):
    """Install only verified market inputs into the new work directory under its process lock."""
    names = ("cache/bars.bin", "cache/catalog.json", "qualification.json")
    missing = [name for name in names if not (work / name).is_file()]
    if not missing:
        return
    catalog = source / "cache/catalog.json"
    if sha(catalog) != approved["catalog_sha256"]:
        raise ValueError(f"Unexpected source catalog for cache reuse: {catalog}")
    wanted = {
        "cache/bars.bin": json.loads(catalog.read_text())["bars_sha256"],
        "cache/catalog.json": approved["catalog_sha256"],
        "qualification.json": approved["qualification_sha256"],
    }
    with tempfile.TemporaryDirectory(dir=work) as name:
        stage = Path(name)
        (stage / "cache").mkdir()
        for filename in missing:
            file = stage / filename
            try:
                file.hardlink_to(source / filename)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.copyfile(source / filename, file)
            if sha(file) != wanted[filename]:
                raise ValueError(
                    f"Unexpected digest for cache reuse: {source / filename}"
                )
        (work / "cache").mkdir(exist_ok=True)
        for filename in missing:
            os.replace(stage / filename, work / filename)
    print(f"Reused verified market cache and qualification from {source}", flush=True)


def confirm(market, work, ident, device, approved):
    download = work / "download"
    prior = json.loads((download / "development-decision.json").read_text())
    if prior["identity"] != ident or not prior["confirmable_scope"]:
        raise ValueError("No qualified development scope for confirmation")
    recorded = json.loads((download / "development-review.tar.gz.json").read_text())
    if recorded["members"]["decision.json"] != sha(
        download / "development-decision.json"
    ):
        raise ValueError("Development selection changed after publication")
    dev_results = []
    for seed in DESIGN["seeds"]:
        results_file = work / f"seed-{seed}" / "development" / "metrics.json"
        if recorded["members"][f"seed-{seed}/metrics.json"] != sha(results_file):
            raise ValueError("Development metrics changed after publication")
        dev_results.append(json.loads(results_file.read_text()))
    allowed = {
        p: v
        for p, v in shared_scope(dev_results).items()
        if int(p) in approved["confirmable_periods"]
    }
    if allowed != prior["confirmable_scope"]:
        raise ValueError("Confirmation must use the two-seed development intersection")
    results = [
        score_seed(market, work, ident, s, device, "final", allowed)
        for s in DESIGN["seeds"]
    ]
    passed = shared_scope(results)
    for period, by_band in passed.items():
        for band, uses in list(by_band.items()):
            by_band[band] = [u for u in uses if u in allowed[period][band]]
    confirmed = {
        p: {b: u for b, u in v.items() if u}
        for p, v in passed.items()
        if any(v.values())
    }
    primary_tags = {"price", "turn"}
    nominated = primary_tags <= set(allowed.get("1", {}).get("65-256", []))
    primary_cells = [r.get("1", {}).get("bands", {}).get("65-256", {}) for r in results]
    supported = all(
        c.get("status") == "scored" and c.get("turn_available") for c in primary_cells
    )
    primary = "not_nominated"
    if nominated and not supported:
        primary = "insufficient_support"
    elif nominated:
        primary = (
            "confirmed"
            if primary_tags <= set(confirmed.get("1", {}).get("65-256", []))
            else "not_confirmed"
        )
    save_json(
        download / "confirmation.json",
        {
            "identity": ident,
            "eligible": allowed,
            "confirmed": confirmed,
            "primary_one_minute_65_to_256": primary,
            "turn_deadband_log_bp": EVALUATION["turn_deadband_log_bp"],
        },
    )
    review_package(work, "final", download / "confirmation.json")


def execute(args):
    seal = release()
    if args.action == "restore":
        restore(args.package)
        return
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    with (work / "process.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_work(work, seal)
        print(f"Verifying sealed source and market data in {work}", flush=True)
        cache = work / "cache"
        approved = json.loads((ROOT / "configs/qualified.json").read_text())
        if args.reuse_prepared is None and not (cache / "catalog.json").is_file():
            for previous in (
                "babel-price-autoencoder-v1",
                "babel-single-period-v3",
                "babel-single-period-v2",
            ):
                source = work.parent / previous
                if all(
                    (source / f).is_file()
                    for f in (
                        "cache/catalog.json",
                        "cache/bars.bin",
                        "qualification.json",
                    )
                ):
                    args.reuse_prepared = source
                    break
        if args.reuse_prepared is not None:
            reuse_prepared(args.reuse_prepared, work, approved)
        elif not (cache / "catalog.json").exists():
            if not (Path(args.data) / "month_contracts" / "bars").is_dir():
                raise FileNotFoundError(
                    f"Expected qualified source root at {args.data}"
                )
            if shutil.disk_usage(work).free < 4 * (1 << 30):
                raise OSError("Allow at least 4 GiB for CPU preparation")
            prepare(Path(args.data), cache)
        market = Market(cache)
        if market.receipt != approved["catalog_sha256"]:
            raise ValueError(
                "Prepared source differs from the approved raw qualification"
            )
        if not (work / "qualification.json").exists():
            save_json(work / "qualification.json", qualification(market))
        if sha(work / "qualification.json") != approved["qualification_sha256"]:
            raise ValueError(
                "Qualification denominators differ from the reviewed source"
            )
        print(
            "Verified full windows and market splits. Training periods:",
            approved["training_periods"],
            flush=True,
        )
        if args.action == "prepare":
            return
        print(
            f"Output {work}, {shutil.disk_usage(work).free / 2**30:.1f} GiB free; allow about 24 GiB after verified cache for fresh checkpoints, packages and clean restore.",
            flush=True,
        )
        if not (work / "wall-clock.json").is_file():
            raise RuntimeError("Start this 24-hour trial through scripts/autodl.sh")
        device = device_setup()
        ident = {
            "release": seal,
            "release_commit": release_commit(),
            "catalog": market.receipt,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "capability": list(torch.cuda.get_device_capability(device)),
        }
        card = preflight(market, work, ident, device)
        plan = lock_plan(work, card, ident)
        target = plan["training_steps"]
        if target is None:
            raise TimeBudgetExceeded(
                "Neither seed was started: the measured full two-seed minimum does not fit the remaining 24-hour window"
            )
        ident = {
            **ident,
            "training_steps": target,
            "plan_sha256": sha(work / "plan.json"),
        }
        print(
            f"Locked both seeds at {target} updates each; {card['p90_seconds']:.2f}s/update (p90), {card['peak_reserved'] / 2**30:.1f} GiB reserved; budgeted {plan['two_seed_seconds_by_tier_including_reserve'][str(target)] / 3600:.2f}h including headroom",
            flush=True,
        )
        if args.action == "preflight":
            return
        download = work / "download"
        if args.action == "confirm":
            confirm(market, work, ident, device, approved)
            return
        if args.action == "run":
            check_remaining_pair(work, plan)
            if not any(work.glob("seed-*/latest.json")):
                need = 5 * card["checkpoint_bytes"] + 2 * (1 << 30)
                if shutil.disk_usage(work).free < need:
                    raise OSError(
                        f"Fresh trial needs {need / 2**30:.1f} GiB available on the data disk after cache"
                    )
            run_probe(market, work, ident, card["micro_pairs"], device)
        results = []
        for seed in DESIGN["seeds"]:
            if args.action == "run":
                train(market, work, ident, seed, card["micro_pairs"], device, plan)
            if args.action in ("run", "evaluate"):
                results.append(
                    score_seed(market, work, ident, seed, device, "development")
                )
                export(work / f"seed-{seed}", download, work / "preflight.json")
        if results:
            scope = shared_scope(results)
            confirmable = {
                p: v
                for p, v in scope.items()
                if int(p) in approved["confirmable_periods"]
            }
            verdict = {
                "identity": ident,
                "scope": scope,
                "seeds": DESIGN["seeds"],
                "objective": "single-state joint physical price reconstruction",
                "steps": target,
                "primary_one_minute_65_to_256": primary_verdict(results),
                "all_eligible_distance_bands": full_ranges(scope),
                "confirmable_scope": confirmable,
                "turn_deadband_log_bp": EVALUATION["turn_deadband_log_bp"],
                "final_scored": False,
                "automatic_extension": False,
            }
            save_json(download / "development-decision.json", verdict)
            review_package(work, "development", download / "development-decision.json")
            print("Development complete; qualified scope:", scope, flush=True)
            if args.action == "run" and args.confirm_if_qualified and confirmable:
                confirm(market, work, ident, device, approved)


def save_interrupted(work, action, error):
    # On the same volume a hard link pins each resumable checkpoint without copying gigabytes.
    download = work / "download"
    dest = download / f"interrupted-{time.time_ns()}"
    dest.mkdir(parents=True)
    pointers = {}
    for pointer in sorted(work.glob("seed-*/latest.json")):
        info = json.loads(pointer.read_text())
        src = pointer.parent / info["file"]
        if src.is_file() and src.stat().st_size > 0:
            name = pointer.parent.name + "-" + src.name
            (dest / name).hardlink_to(src)
            if sha(dest / name) != info["sha256"]:
                raise ValueError("Interrupted checkpoint digest mismatch")
            pointers[pointer.parent.name] = {**info, "snapshot_file": name}
    save_json(
        dest / "interruption.json",
        {
            "stage": action,
            "error_type": type(error).__name__,
            "error": str(error),
            "release_sha256": sha(ROOT / "release.json"),
            "checkpoints": pointers,
            "status": "interrupted",
            "restore_verified": False,
        },
    )
    print(f"Interruption record and available checkpoints: {dest}", flush=True)


def terminate(_signal, _frame):
    raise KeyboardInterrupt("SIGTERM")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action",
        choices=[
            "prepare",
            "preflight",
            "evaluate",
            "run",
            "confirm",
            "restore",
        ],
    )
    ap.add_argument(
        "--data", default=os.getenv("BABEL_DATA_ROOT", "/root/autodl-tmp/tqdata_2015")
    )
    ap.add_argument(
        "--work",
        default=DEFAULT_WORK,
    )
    ap.add_argument(
        "--reuse-prepared",
        type=Path,
        metavar="WORK",
        help="Reuse verified cache and qualification from a previous work directory.",
    )
    ap.add_argument("--package", type=Path)
    ap.add_argument(
        "--confirm-if-qualified",
        action="store_true",
        help="After both seeds qualify, confirm only their nominated cells on the final panel, within the same clock",
    )
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, terminate)
    try:
        execute(args)
    except TimeBudgetExceeded as error:
        budget_stop(Path(args.work), error)
        print(error, flush=True)
        raise SystemExit(124) from error
    except (Exception, KeyboardInterrupt) as error:
        if args.action != "restore" and not isinstance(error, BlockingIOError):
            work = Path(args.work)
            if (work / "experiment-owner.json").is_file():
                try:
                    if json.loads((work / "experiment-owner.json").read_text()).get(
                        "release"
                    ) != sha(ROOT / "release.json"):
                        raise ValueError(
                            "No interruption output in a foreign work directory"
                        )
                    save_interrupted(work, args.action, error)
                except (OSError, ValueError) as save_error:
                    print(
                        f"Could not finish interruption snapshot: {save_error}",
                        flush=True,
                    )
        raise


if __name__ == "__main__":
    main()
