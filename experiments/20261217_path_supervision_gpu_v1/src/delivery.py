"""Atomic trio checkpoints and standalone clean-process restore."""

import os
import sys
import subprocess
import tempfile
import time
from pathlib import Path
import torch
import numpy as np
from .identity import ROOT, CFG, read, save, check, sha, release
from .pack import pack, unpack, write_state
from .data import digest
from .train import Trial, ARMS, resume, fingerprint
from .evaluate import roundtrip, archive


def inventory():
    return {
        "experiment/" + k: ROOT / k
        for k in [*read(ROOT / "release.json")["files"], "release.json"]
    }


def stamp(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def bind(work, plan, panels):
    archive(work / "panels.npz", panels)
    plan = {**plan, "addresses": stamp(work / "panels.npz")}
    save(work / "plan.json", plan)
    save(work / "plan-receipt.json", stamp(work / "plan.json"))
    return sha(work / "plan.json")


def verify(work, trial):
    f = work / "plan.json"
    check(f, read(work / "plan-receipt.json"))
    plan = read(f)
    if (
        plan["trial"] != trial
        or plan["source"]["release"] != release()
        or plan["protocol"] != CFG
    ):
        raise ValueError("unexpected plan")
    check(work / "panels.npz", plan["addresses"])
    with np.load(work / "panels.npz", allow_pickle=False) as panels:
        for k in panels:
            if plan["exposure"][k]["sha256"] != digest(panels[k]):
                raise ValueError("address mismatch")
    return plan, sha(f)


def witness(t, q):
    result = {}
    for k, model in [("parent", t.base), *t.models.items()]:
        stored, prices, *_ = roundtrip(model.memory, q)
        result[k] = [torch.from_numpy(stored), torch.from_numpy(prices)]
    return result


def manifest(work):
    return {k: work / k for k in ("plan.json", "plan-receipt.json", "panels.npz")}


def restore_core(root, device):
    for k, meta in read(root / "members.json").items():
        check(root / k, meta)
    ex = torch.load(root / "witness.pt", weights_only=True, map_location="cpu")
    pilot = "next" in ex
    plan, token = verify(root, pilot)
    limits = (
        [CFG["preflight_base"], CFG["preflight_steps"]]
        if pilot
        else [CFG["base_steps"], CFG["branch_steps"]]
    )
    t = Trial(ex["seed"], device, *limits)
    resume(t, root, token)
    if t.step != t.total - int(pilot):
        raise ValueError("terminal checkpoint")
    out = witness(t, ex["q"].numpy())
    for k in ("parent", *ARMS):
        for a, b in zip(out[k], ex["prediction"][k], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    if pilot:
        t.advance(ex["next"].numpy())
        t.verify()
        if {k: fingerprint(m) for k, m in t.models.items()} != ex["continued"]:
            raise ValueError("resumed step differs")
    else:
        if plan["pilots"][str(t.seed)]["initial"] != t.base_init:
            raise ValueError("seed differs")
        scoring = read(root / f"score-{t.seed}.json")
        for k in ARMS:
            if fingerprint(t.models[k].memory) != scoring[k]["weights"]:
                raise ValueError("score model mismatch")
    print(
        "Clean restore verified parent, A/B/C, AdamW, saved vectors, prices and "
        + ("next step" if pilot else "score identities"),
        flush=True,
    )


def publish(work, t, q, following=None):
    folder = work / f"seed-{t.seed}"
    note = read(folder / "latest.json")
    if t.step != note["step"] or note["plan"] != sha(work / "plan.json"):
        raise ValueError("not current")
    check(folder / note["file"], note)
    ex = dict(seed=t.seed, q=torch.tensor(q), prediction=witness(t, q))
    files = {**inventory(), **manifest(work)}
    if following is not None:
        if not read(work / "plan.json")["trial"]:
            raise ValueError("continuation restricted to disposable trial")
        t.advance(following)
        ex.update(
            next=torch.tensor(following),
            continued={k: fingerprint(m) for k, m in t.models.items()},
        )
    else:
        for path in seed_files(work, t.seed):
            files[path.name] = path
    write_state(folder / "witness.pt", ex)
    files.update({k: folder / k for k in ("witness.pt", "latest.json", note["file"])})
    dest = work / "download" / f"path-trio-{t.seed}.tar.gz"
    receipt = pack(dest, files)
    if t.device.type == "cuda":
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp).resolve()
        unpack(dest, receipt, root)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        command = [sys.executable, "-B", "-m", "src.cli", "restore", str(root)]
        subprocess.run(command, cwd=root / "experiment", env=env, check=True)
    save(dest.with_suffix(".gz.json"), receipt)
    return receipt


def seed_files(work, seed):
    files = [f"score-{seed}.json", f"training-{seed}.json"]
    files.extend(f"{seed}-{k}.npz" for k in ("zero", "parent", "initial", *ARMS))
    return [work / "review" / name for name in files]


def check_receipt(work, receipt):
    path = work / "download" / receipt["name"]
    check(path, receipt)
    if read(path.with_suffix(".gz.json")) != receipt:
        raise ValueError("bad sidecar")


def export(work, receipts, decision):
    review = work / "review"
    save(review / "decision.json", decision)
    save(review / "archives.json", receipts)
    files = {**manifest(work)}
    for seed in CFG["seeds"]:
        for f in seed_files(work, seed):
            if f.suffix == ".npz":
                # Full per-position projections stay in the model archive.
                reduced = review / "compact" / f.name
                with np.load(f, allow_pickle=False) as table:
                    archive(
                        reduced,
                        {k: table[k] for k in table.files if k != "local_projection"},
                    )
                files[f.name] = reduced
            else:
                files[f.name] = f
        key = f"seed-{seed}/latest.json"
        files[key] = work / key
    for key in ["fixed.json", "fixed.npz", "decision.json", "archives.json"]:
        files[key] = review / key
    dest = work / "download" / "path-review.tar.gz"
    note = pack(dest, files)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        unpack(dest, note, Path(tmp))
    save(dest.with_suffix(".gz.json"), note)
    for item in [note, *receipts.values()]:
        check_receipt(work, item)
    save(
        work / "complete.json",
        dict(
            plan=sha(work / "plan.json"),
            review=note,
            archives=receipts,
            decision=decision,
        ),
    )
    print("Development complete", decision["scope"], flush=True)
    print("Review", dest, note["sha256"], flush=True)


def preserve(work, cmd, exc):
    path = work / "download" / f"interrupted-{time.time_ns()}"
    path.mkdir(parents=True, exist_ok=False)
    save(path / "stop.json", dict(command=cmd, reason=repr(exc), completed=False))
    assets = {**inventory(), "stop.json": path / "stop.json"}
    for name, f in manifest(work).items():
        if f.is_file():
            assets[name] = f
    for seed in CFG["seeds"]:
        folder = work / f"seed-{seed}"
        if (folder / "latest.json").is_file():
            meta = read(folder / "latest.json")
            f = folder / f"step-{int(meta['step'])}.pt"
            check(f, meta)
            for q in (f, folder / "latest.json"):
                assets[folder.name + "/" + q.name] = q
    note = pack(path / "partial.tar.gz", assets)
    save(path / "partial.tar.gz.json", note)
    print("Partial only. Keep work folder and logs.", path, flush=True)
