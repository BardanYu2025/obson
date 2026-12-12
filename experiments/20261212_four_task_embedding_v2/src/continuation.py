"""Import one stopped, sealed two-seed run into an independent continuation."""

import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path
from contextlib import contextmanager

from .balance import balanced_weights
from .common import DESIGN, ROOT, atomic, save_json, sha
from .budget import training_steps

DEFAULT_SOURCE = "/root/autodl-tmp/babel-four-task-embedding"
DEFAULT_WORK = DEFAULT_SOURCE + "-resume"
PARENT = json.loads((ROOT / "experiment.json").read_text())["predecessor"]
METADATA = (
    "plan.json",
    "wall-clock.json",
    "qualification.json",
    "loss-balance.json",
    "initialization-plan.json",
    "preflight.json",
)


def read(path):
    return json.loads(path.read_text())


@contextmanager
def exclusive(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def parent_identity(work, environment):
    """Validate the historical plan as evidence, independent of today's time."""
    plan = read(work / "plan.json")
    card = read(work / "preflight.json")
    balance = read(work / "loss-balance.json")
    initial = read(work / "initialization-plan.json")
    clock = read(work / "wall-clock.json")
    weights = balance["weights"]
    norms = [row["norms"] for row in balance["measurements"]]
    base = {
        **environment,
        "release": PARENT["release_sha256"],
        "release_commit": PARENT["commit"],
    }
    calibrated = {
        **base,
        "loss_balance_sha256": sha(work / "loss-balance.json"),
        "loss_weights": weights,
    }
    paired = {**calibrated, "paired_initializations": initial["by_seed"]}
    if (
        balance["identity"] != base
        or balanced_weights(norms)[0] != weights
        or initial["identity"] != calibrated
        or set(initial["by_seed"]) != set(DESIGN["resume_steps"])
        or card["identity"] != paired
        or card["loss_weights"] != weights
        or plan["identity"] != paired
        or plan["preflight_sha256"] != sha(work / "preflight.json")
        or plan["clock_sha256"] != sha(work / "wall-clock.json")
        or clock["release"] != base["release"]
        or card["micro_pairs"] != DESIGN["resume_micro"]
        or plan["micro_pairs"] != DESIGN["resume_micro"]
    ):
        raise ValueError("Parent plan, devices, calibration or initialization changed")
    ident = {
        **paired,
        "training_steps": training_steps(plan),
        "plan_sha256": sha(work / "plan.json"),
        "arm": "local",
    }
    probe = read(work / "local/fit-control.json")
    if probe["identity"] != ident or probe["seen_window_fit"] is not True:
        raise ValueError("Missing successful parent fit control")
    return ident


def copy_committed_traces(source, dest, step):
    # A power loss can leave a partial JSON row or observations after the last
    # atomic checkpoint. Archive only committed rows on the new training chain.
    for path in sorted(source.glob("*.jsonl")):
        rows = []
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n") or json.loads(line)["step"] > step:
                    break
                rows.append(line)
        committed = b"".join(rows)
        if source == dest:
            if len(committed) == path.stat().st_size:
                continue
            archive = dest.parent / "interrupted-traces" / path.name
            archive.parent.mkdir(exist_ok=True)
            if not archive.exists():
                archive.hardlink_to(path)
        with atomic(dest / path.name) as temp:
            temp.write_bytes(committed)


def stage(source, work, owner, environment):
    if read(source / "experiment-owner.json") != {
        "experiment": PARENT["experiment"],
        "release": PARENT["release_sha256"],
    }:
        raise ValueError("Unexpected parent experiment or release")
    arm = work / "local"
    (arm / "download").mkdir(parents=True)
    for name in METADATA:
        if sha(source / name) != sha(source / "local" / name):
            raise ValueError(f"Parent metadata differs between root and local: {name}")
        shutil.copyfile(source / name, work / name)
        shutil.copyfile(work / name, arm / name)
    shutil.copyfile(source / "local/fit-control.json", arm / "fit-control.json")
    parent = parent_identity(work, environment)
    (work / "cache").mkdir()
    for name in ("bars.bin", "catalog.json"):
        (work / "cache" / name).hardlink_to(source / "cache" / name)
    pointers = {}
    for seed, step in DESIGN["resume_steps"].items():
        old = source / "local" / f"seed-{seed}"
        new = arm / old.name
        pointer = read(old / "latest.json")
        if pointer["step"] != step or pointer["file"] != f"step-{step}.pt":
            raise ValueError(f"Unexpected parent checkpoint for seed {seed}")
        if (old / "stability-stop.json").exists():
            raise ValueError("Cannot bypass a parent stability stop")
        new.mkdir()
        snapshot = new / pointer["file"]
        snapshot.hardlink_to(old / snapshot.name)
        if sha(snapshot) != pointer["sha256"]:
            raise ValueError(f"Parent checkpoint digest mismatch: {seed}")
        print(f"Verified seed {seed} checkpoint at step {step}", flush=True)
        pointers[seed] = pointer
        save_json(new / "latest.json", pointer)
        shutil.copyfile(old / "initialization.json", new / "initialization.json")
        for section in ("gradients", "fit", "tasks"):
            shutil.copytree(
                old / section, new / section, ignore=shutil.ignore_patterns(".*")
            )
        copy_committed_traces(old / "traces", new / "traces", step)
        if step == parent["training_steps"]:
            done = read(old / "development/complete.json")
            if (
                done["checkpoint"] != pointer["sha256"]
                or "metrics.json" not in done["outputs"]
            ):
                raise ValueError("Completed seed development evidence is missing")
            shutil.copytree(old / "development", new / "development")
            shutil.copyfile(old / "witness.pt", new / "witness.pt")
            archive = f"seed-{seed}.tar.gz"
            old_exports = source / "local/download"
            receipt = read(old_exports / (archive + ".json"))
            if (
                receipt["checkpoint"] != pointer["sha256"]
                or not receipt["clean_cuda_restore"]
            ):
                raise ValueError("Completed seed export does not match its checkpoint")
            (arm / "download" / archive).hardlink_to(old_exports / archive)
            save_json(arm / "download" / (archive + ".json"), receipt)
    record = {
        "owner": owner,
        "parent": {"identity": parent, "checkpoints": pointers},
        "wall_deadline": None,
        "source_directory": str(source),
    }
    save_json(work / "experiment-owner.json", owner)
    save_json(work / "continuation.json", record)
    save_json(arm / "continuation.json", record)


def open_run(source, work, owner, environment):
    if source == work or source in work.parents or work in source.parents:
        raise ValueError("Continuation requires its own sibling output directory")
    if not work.exists():
        print("Importing verified checkpoints into a separate directory", flush=True)
        with (
            exclusive(source / "supervisor.lock"),
            exclusive(source / "process.lock"),
            tempfile.TemporaryDirectory(dir=work.parent, prefix=".four-task-") as tmp,
        ):
            staging = Path(tmp) / work.name
            stage(source, staging, owner, environment)
            os.rename(staging, work)
    if read(work / "experiment-owner.json") != owner:
        raise ValueError("Continuation belongs to a different release")
    for name in (*METADATA, "continuation.json"):
        if sha(work / name) != sha(work / "local" / name):
            raise ValueError(f"Continuation metadata mismatch: {name}")
    record = read(work / "continuation.json")
    parent = parent_identity(work, environment)
    if (
        record["owner"] != owner
        or record["parent"]["identity"] != parent
        or record["source_directory"] != str(source)
        or record["wall_deadline"] is not None
    ):
        raise ValueError("Continuation identity changed")
    for seed, step in DESIGN["resume_steps"].items():
        if record["parent"]["checkpoints"][seed]["step"] != step:
            raise ValueError("Parent checkpoint step changed")
        folder = work / "local" / f"seed-{seed}"
        pointer = read(folder / "latest.json")
        if pointer["file"] != f"step-{pointer['step']}.pt":
            raise ValueError("Unexpected filename in continuation")
        if not (folder / pointer["file"]).is_file():
            raise ValueError(f"Missing checkpoint for seed {seed}")
        if (folder / "stability-stop.json").exists():
            raise ValueError("Run stopped for instability")
        initial = read(folder / "initialization.json")
        if initial != {
            "seed": int(seed),
            "arm": "local",
            "learned_parameter_sha256": parent["paired_initializations"][seed],
        }:
            raise ValueError("Seed initialization record changed")
    return {
        **parent,
        "release": owner["release"],
        "release_commit": owner["release_commit"],
        "parent": record["parent"],
        "continuation_sha256": sha(work / "continuation.json"),
    }
