"""Verify the immutable AutoDL parent and atomically create a child run at the verified parent step."""

import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from .assets import (
    environment,
    load_checkpoint,
    save_checkpoint,
    rng_state,
    restore_rng,
)
from .common import digest, identity, json_file, read_json
from .evaluation import evaluate
from .runtime import CFG, network, panel_fingerprint, configure_writer


def unpack_parent(archive, to, pin, release):
    # The pinned outer SHA authenticates every byte. Only read the required run files.
    if digest(archive) != pin["sha256"]:
        raise ValueError(f"Parent archive SHA mismatch: {archive}")
    names = {
        "run/run.json",
        "run/checkpoints.json",
        "run/complete.json",
        "run/endpoint-evidence.npz",
        "run/scores.json",
    }
    seen = set()
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            path = Path(m.name)
            if m.name == "experiment/release.json":
                if (
                    hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                    != release["release_sha256"]
                ):
                    raise ValueError("Wrong parent source release")
            elif m.name in names or (
                path.parent == Path("run/weights") and path.suffix == ".pt"
            ):
                if not m.isfile():
                    raise ValueError("Unexpected parent entry")
                dest = to / path.relative_to("run")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as out:
                    shutil.copyfileobj(tar.extractfile(m), out, 1 << 20)
            else:
                continue
            if m.name in seen:
                raise ValueError("Duplicate parent archive member")
            seen.add(m.name)
    if not names.union({"experiment/release.json"}).issubset(seen):
        raise ValueError("Incomplete parent archive")


def load_parent(folder, model, opt, seed, cfg):
    pin = cfg["parents"][str(seed)]
    meta = read_json(folder / "run.json")
    complete = read_json(folder / "complete.json")
    if (
        meta["seed"] != seed
        or meta["arm"] != "moe"
        or meta["release"] != cfg["parent_release"]
        or identity(meta) != pin["run"]
        or complete["run"] != pin["run"]
        or complete["steps"] != cfg["parent_step"]
        or complete["exposure"] != pin["exposure"]
        or complete["prices"] != digest(folder / "endpoint-evidence.npz")
        or complete["scores"] != digest(folder / "scores.json")
    ):
        raise ValueError("Parent identity, exposure or endpoint evidence mismatch")
    step, trace = load_checkpoint(folder, "last", model, opt, pin["run"])
    if step != cfg["parent_step"] or trace["exposure"] != pin["exposure"]:
        raise ValueError("Wrong parent checkpoint or exposure")
    if not opt.state or not all(
        abs(group["lr"] - cfg["continuation_lr"]) < 1e-14 for group in opt.param_groups
    ):
        raise ValueError("Expected the parent's terminal AdamW state and learning rate")
    return meta, trace


def initialize(
    folder, seed, package_dir, release, corpus, stats, device, variant="control"
):
    pin = CFG["parents"][str(seed)]
    hardware = environment()
    if folder.exists():
        meta = read_json(folder / "run.json")
        if (
            meta["seed"] != seed
            or meta["variant"] != variant
            or meta["arm"] != "moe"
            or meta["release"] != release
            or meta["parent"] != pin
            or meta["environment"] != hardware
        ):
            raise ValueError(f"Different continuation identity at {folder}")
        verify_baseline(folder, meta)
        return meta

    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".initialize-", dir=folder.parent) as tmp:
        parent, child = Path(tmp) / "parent", Path(tmp) / "child"
        child.mkdir()
        print(
            f"moe-{seed}: verifying parent archive and replaying step {CFG['parent_step']}",
            flush=True,
        )
        unpack_parent(package_dir / pin["name"], parent, pin, CFG["parent_release"])
        model, opt = network("moe", seed, stats, device)
        source, trace = load_parent(parent, model, opt, seed, CFG)
        parent_rng = rng_state()
        configure_writer(model, opt, variant, seed)
        scores, data = evaluate(model, corpus, stats, CFG, device)
        if (
            scores != read_json(parent / "scores.json")
            or panel_fingerprint(data) != CFG["panel_sha256"]
            or scores["four_hits"] != pin["four_hits"]
            or scores["interior"]["hits"] != pin["turn_hits"]
        ):
            raise ValueError("Parent replay differs from the archived MoE baseline")
        with np.load(parent / "endpoint-evidence.npz", allow_pickle=False) as prior:
            if set(prior.files) != set(data):
                raise ValueError("Parent replay evidence schema mismatch")
            for key, arr in data.items():
                np.testing.assert_array_equal(prior[key], arr)
        for name, target in [
            ("scores.json", "parent-scores.json"),
            ("endpoint-evidence.npz", "parent-prices.npz"),
        ]:
            (parent / name).rename(child / target)
        meta = dict(
            arm="moe",
            seed=seed,
            variant=variant,
            parent=pin,
            micro=source["micro"],
            release=release,
            environment=hardware,
            parent_scores=digest(child / "parent-scores.json"),
            parent_prices=digest(child / "parent-prices.npz"),
        )
        if meta["micro"] not in (1, 2, 4):
            raise ValueError("Unexpected parent microbatch size")
        json_file(child / "run.json", meta)
        # Evaluation should not advance the training RNG; reload it from the parent unconditionally.
        restore_rng(parent_rng)
        ledger = dict(exposure=trace["exposure"], elapsed_seconds=0.0, progress=[])
        save_checkpoint(child, model, opt, CFG["parent_step"], ledger, identity(meta))
        child.rename(folder)
    return meta


def verify_baseline(folder, meta):
    if (
        digest(folder / "parent-scores.json") != meta["parent_scores"]
        or digest(folder / "parent-prices.npz") != meta["parent_prices"]
    ):
        raise ValueError("Child baseline changed")
