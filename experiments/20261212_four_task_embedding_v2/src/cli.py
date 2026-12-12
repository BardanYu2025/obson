"""AutoDL continuation and standalone restoration. Real model work requires CUDA."""

import argparse
import gc
import json
import shutil
import signal
import time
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
from .data import Market
from .prices import batch
from .budget import training_steps
from .continuation import DEFAULT_SOURCE, DEFAULT_WORK, exclusive, open_run, read
from .evaluate import evaluate, shared_scope
from .model import Learner
from .package import restore, review_package, witness, auxiliary_witness
from .runtime import device_setup, read_checkpoint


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
    net = (
        Learner(
            arm=identity.get("arm", "local"), loss_weights=identity.get("loss_weights")
        )
        .to(device)
        .eval()
    )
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
                {
                    "input": x.cpu(),
                    "anchor": anchor.cpu(),
                    "z": state,
                    "price": prices,
                    "auxiliary": auxiliary_witness(net, x),
                },
                temp,
            )
    result = evaluate(market, net, device, dest, split, allowed)
    if split == "development":
        from .diagnostics import development_diagnostics

        development_diagnostics(net, market, device, dest)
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
    from .matrix import run_matrix

    work = Path(args.work).resolve()
    source = Path(args.source).resolve()
    work.parent.mkdir(parents=True, exist_ok=True)
    owner = {
        "experiment": ROOT.name,
        "release": seal,
        "release_commit": release_commit(),
    }
    with exclusive(work.parent / ("." + work.name + ".lock")):
        device = device_setup()
        approved = read(ROOT / "configs/qualified.json")
        environment = {
            "catalog": approved["catalog_sha256"],
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "capability": list(torch.cuda.get_device_capability(device)),
        }
        print(f"Resuming without a wall deadline. Output: {work}", flush=True)
        ident = open_run(source, work, owner, environment)
        market = Market(work / "cache")
        if (
            market.receipt != approved["catalog_sha256"]
            or sha(work / "qualification.json") != approved["qualification_sha256"]
        ):
            raise ValueError("Prepared market or qualification changed")
        card = read(work / "preflight.json")
        if (card["gpu"], card["total_bytes"]) != (
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_properties(device).total_memory,
        ):
            raise ValueError("Expected the original GPU profile")
        print(
            f"Verified market and locked plan, {shutil.disk_usage(work).free / 2**30:.1f} GiB free",
            flush=True,
        )
        try:
            run_matrix(args, market, work, ident, device, approved)
        except (Exception, KeyboardInterrupt) as error:
            try:
                save_interrupted(work, args.action, error)
            except (OSError, ValueError) as snapshot_error:
                print(
                    f"Could not finish interruption snapshot: {snapshot_error}",
                    flush=True,
                )
            raise


def save_interrupted(work, action, error):
    # On the same volume a hard link pins each resumable checkpoint without copying gigabytes.
    download = work / "download"
    dest = download / f"interrupted-{time.time_ns()}"
    dest.mkdir(parents=True)
    pointers = {}
    for pointer in sorted(
        list(work.glob("seed-*/latest.json")) + list(work.glob("*/seed-*/latest.json"))
    ):
        info = json.loads(pointer.read_text())
        src = pointer.parent / info["file"]
        if src.is_file() and src.stat().st_size > 0:
            key = str(pointer.parent.relative_to(work))
            name = key.replace("/", "-") + "-" + src.name
            (dest / name).hardlink_to(src)
            if sha(dest / name) != info["sha256"]:
                raise ValueError("Interrupted checkpoint digest mismatch")
            pointers[key] = {**info, "snapshot_file": name}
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
    ap.add_argument("action", choices=("run", "evaluate", "confirm", "restore"))
    ap.add_argument("--work", default=DEFAULT_WORK)
    ap.add_argument("--source", default=DEFAULT_SOURCE)
    ap.add_argument("--package", type=Path)
    ap.add_argument("--confirm-if-qualified", action="store_true")
    signal.signal(signal.SIGTERM, terminate)
    execute(ap.parse_args())


if __name__ == "__main__":
    main()
