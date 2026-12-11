"""AutoDL entry for the bounded frozen 96G turn diagnosis."""

import argparse
import fcntl
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from .common import ROOT, release, release_commit, save_json, sha
from .delivery import export
from .diagnose import audit_seed, preflight_seed, run_seed
from .market import CONFIG, Market, cohort, find_cache
from .parents import assets


def device_setup():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Frozen forwards require a BF16-capable AutoDL CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(
        min(0.90, (84 * (1 << 30)) / total), device
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return device


def isolated_replay(work, cmd):
    seal = json.loads((ROOT / "release.json").read_text())
    with tempfile.TemporaryDirectory(prefix=".replay-", dir=work) as directory:
        clean = Path(directory)
        for name in ("release.json", *seal["files"]):
            dest = clean / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        subprocess.run(cmd, cwd=clean, env=env, check=True)


def execute(args):
    parent, work = args.parent.resolve(), args.work.resolve()
    if parent.name == "download" and (parent.parent / "cache").is_dir():
        parent = parent.parent
    if work == parent or parent in work.parents or work in parent.parents:
        raise ValueError("Give this diagnosis a separate sibling output directory")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "run.lock").open("a") as lock:
        if args.check_seed is None:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"Diagnosis already running in {work}")
        device = device_setup()
        latest = work / "identity.json"
        commit = (
            release_commit()
            if args.check_seed is None
            else json.loads(latest.read_text())["commit"]
        )
        identity = {
            "release": release(),
            "commit": commit,
            "cohort_sha256": sha(ROOT / "configs/cohort.json"),
            "parents": CONFIG["parents"],
            "catalog_sha256": CONFIG["identity"]["catalog"],
            "bars_sha256": CONFIG["bars_sha256"],
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "capability": list(torch.cuda.get_device_capability(device)),
        }
        print(
            f"CUDA {torch.cuda.get_device_name(device)}. Checking source, parent references and market cache.",
            flush=True,
        )
        if latest.exists() and json.loads(latest.read_text()) != identity:
            raise ValueError(
                "Existing diagnostic directory belongs to another identity"
            )
        if args.check_seed is None:
            save_json(latest, identity)
        cache = find_cache(parent, args.cache, args.data, work)
        market = Market(cache)
        fitted, panel = cohort(market)
        if args.check_seed is not None:
            seed = args.check_seed
            folder = work / f"seed-{seed}"
            audit_seed(folder, identity, seed)
            with assets(parent, work, seed) as (checkpoint, history):
                result = run_seed(
                    seed,
                    checkpoint,
                    history,
                    market,
                    fitted,
                    panel,
                    folder,
                    identity,
                    device,
                    True,
                )
            save_json(
                folder / "replay.json", {"identity": identity, "seed": seed, **result}
            )
            print(
                f"Seed {seed}: clean process reproduced the full paired panel",
                flush=True,
            )
            return
        print(
            f"{len(fitted)} disjoint fit windows; {sum(panel['inside'])} paired development windows. Parents receive zero updates.",
            flush=True,
        )
        for seed in (42, 43):
            print(
                f"Preflight: seed {seed}, pinned weights and original decoder replay",
                flush=True,
            )
            with assets(parent, work, seed) as (checkpoint, history):
                preflight_seed(seed, checkpoint, history, market, panel, device)
        for seed in (42, 43):
            folder = work / f"seed-{seed}"
            folder.mkdir(exist_ok=True)
            if (folder / "complete.json").exists():
                audit_seed(folder, identity, seed)
                print(
                    f"Seed {seed}: verified completed fit, resuming at replay",
                    flush=True,
                )
            else:
                with assets(parent, work, seed) as (checkpoint, history):
                    run_seed(
                        seed,
                        checkpoint,
                        history,
                        market,
                        fitted,
                        panel,
                        folder,
                        identity,
                        device,
                    )
            gc.collect()
            torch.cuda.empty_cache()
            cmd = [
                sys.executable,
                "-m",
                "src.run",
                "--check-seed",
                str(seed),
                "--parent",
                str(parent),
                "--work",
                str(work),
                "--cache",
                str(cache.resolve()),
            ]
            isolated_replay(work, cmd)
        path, decision = export(work, identity)
        print(f"Completed: {decision}\nReview bundle: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent",
        type=Path,
        default=Path("/root/autodl-tmp/babel-price-autoencoder-96g"),
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=Path("/root/autodl-tmp/babel-frozen-turn-localization"),
    )
    parser.add_argument("--cache", type=Path)
    parser.add_argument(
        "--data", type=Path, default=Path("/root/autodl-tmp/tqdata_2015")
    )
    parser.add_argument(
        "--check-seed", type=int, choices=(42, 43), help=argparse.SUPPRESS
    )
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
