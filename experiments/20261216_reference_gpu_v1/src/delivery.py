"""All decoder inputs for the witness are included. Never load an external checkpoint."""

import os
import sys
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from .pack import pack, unpack, write_state
from .identity import ROOT, CFG, release, read, save, sha, check, atomic
from .data import digest, as_inputs
from .train import Pair, tensors
from .history import read_state


def inventory():
    return {
        "experiment/" + k: ROOT / k
        for k in [*read(ROOT / "release.json")["files"], "release.json"]
    }


def stamp(f):
    return dict(bytes=f.stat().st_size, sha256=sha(f))


def save_table(work, table):
    with atomic(work / "schedule.npy") as f:
        with f.open("wb") as s:
            np.save(s, table, allow_pickle=False)


def bind(work, plan):
    save(work / "plan.json", plan)
    return stamp(work / "plan.json")


def verify_plan(work):
    f = work / "plan.json"
    check(f, read(work / "plan-receipt.json"))
    plan = read(f)
    table = np.load(work / "schedule.npy", allow_pickle=False)
    if plan["source"]["release"] != release() or plan["protocol"] != CFG:
        raise ValueError("release mismatch")
    if digest(table) != plan["exposure"]["schedule"] or table.shape != (
        CFG["updates"],
        96,
    ):
        raise ValueError("schedule mismatch")
    return plan, sha(f), table


@torch.no_grad()
def witness(pair, q):
    x, t, _ = tensors(as_inputs(q), pair.device)
    result = []
    for model in pair.models:
        h, s, _, p = read_state(model.eval(), t, x)
        result.extend([v.detach().cpu() for v in (h, s, p)])
    return result


def restore_core(root, device):
    for k, meta in read(root / "members.json").items():
        check(root / k, meta)
    plan, plan_hash, table = verify_plan(root)
    example = torch.load(root / "example.pt", map_location="cpu", weights_only=True)
    pair = Pair(example["seed"], device)
    pair.restore(root, plan_hash, table)
    if pair.step != example["step"]:
        raise ValueError("example step")
    test = witness(pair, example["quotes"].numpy())
    for actual, want in zip(test, example["output"], strict=True):
        torch.testing.assert_close(actual, want, rtol=0, atol=0)
    if "next" in example:
        pair.advance(tensors(as_inputs(example["next"].numpy()), device))
        from .train import fingerprint

        if [fingerprint(m) for m in pair.models] != example["continued"]:
            raise ValueError("resume update")
    if not plan.get("trial"):
        if pair.step != CFG["updates"]:
            raise ValueError("not final")
        with np.load(root / "readers.npz", allow_pickle=False) as readers:
            for j, arm in enumerate(CFG["arms"]):
                w = readers[arm]
                u = test[3 * j + 1].flatten(1).double().numpy()
                output = u @ w[:-1] + w[-1]
                np.testing.assert_allclose(
                    output, example["reader_outputs"][j].numpy(), rtol=1e-10, atol=1e-10
                )
    print("Clean restore verified both models, AdamW, H, U and OHLC", flush=True)


def publish(work, pair, quotes, next_quotes=None):
    from .train import fingerprint

    folder = work / f"seed-{pair.seed}"
    note = read(folder / "latest.json")
    if note["step"] != pair.step:
        raise ValueError("unexpected step")
    checkpoint = folder / note["file"]
    check(checkpoint, note)
    if sha(work / "plan.json") != note["plan"]:
        raise ValueError("changed plan")
    ex = dict(
        seed=pair.seed,
        step=pair.step,
        quotes=torch.tensor(quotes),
        output=witness(pair, quotes),
    )
    files = inventory()
    files.update(
        {k: work / k for k in ["plan.json", "plan-receipt.json", "schedule.npy"]}
    )
    if next_quotes is not None:
        # Only the disposable preflight clone takes this additional step.
        if not read(work / "plan.json").get("trial"):
            raise ValueError("extra update forbidden")
        pair.advance(tensors(as_inputs(next_quotes), pair.device))
        ex.update(
            next=torch.tensor(next_quotes),
            continued=[fingerprint(m) for m in pair.models],
        )
    else:
        files["readers.npz"] = folder / "readers.npz"
        with np.load(files["readers.npz"], allow_pickle=False) as readers:
            ex["reader_outputs"] = []
            for j, arm in enumerate(CFG["arms"]):
                u = ex["output"][3 * j + 1].flatten(1).double().numpy()
                w = readers[arm]
                ex["reader_outputs"].append(torch.from_numpy(u @ w[:-1] + w[-1]))
    write_state(folder / "example.pt", ex)
    files.update(
        {k: folder / k for k in ["example.pt", "latest.json", checkpoint.name]}
    )
    dest = work / "download" / f"reference-pair-{pair.seed}.tar.gz"
    receipt = pack(dest, files)
    if pair.device.type == "cuda":
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp).resolve()
        unpack(dest, receipt, root)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        # Import only the extracted sources in a fresh process.
        subprocess.run(
            [sys.executable, "-B", "-m", "src.cli", "restore", str(root)],
            cwd=root / "experiment",
            env=env,
            check=True,
        )
    save(dest.with_suffix(".gz.json"), receipt)
    return receipt


def export(work, receipts, decision):
    review = work / "review"
    save(review / "decision.json", decision)
    save(review / "archives.json", receipts)
    files = {
        p.name: p
        for p in review.iterdir()
        if not p.name.startswith(".") and p.suffix in (".npz", ".json")
    }
    files.update(
        {k: work / k for k in ["plan.json", "plan-receipt.json", "schedule.npy"]}
    )
    for seed in CFG["seeds"]:
        rel = f"seed-{seed}/latest.json"
        files[rel] = work / rel
    dest = work / "download" / "reference-review.tar.gz"
    receipt = pack(dest, files)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        unpack(dest, receipt, Path(tmp))
    save(dest.with_suffix(".gz.json"), receipt)
    save(
        work / "complete.json",
        dict(
            decision=decision,
            review=receipt,
            archives=receipts,
            plan=sha(work / "plan.json"),
        ),
    )
    print("Development complete", decision["scope"], flush=True)
    print("Review", dest, receipt["sha256"], flush=True)


def preserve(work, command, exc):
    path = work / "download" / f"interrupted-{time.time_ns()}"
    path.mkdir(parents=True, exist_ok=False)
    status = dict(command=command, reason=repr(exc), completed=False)
    save(path / "stop.json", status)
    assets = inventory()
    for name in ["plan.json", "plan-receipt.json", "schedule.npy"]:
        if (work / name).is_file():
            assets[name] = work / name
    for seed in CFG["seeds"]:
        folder = work / f"seed-{seed}"
        if (folder / "latest.json").is_file():
            meta = read(folder / "latest.json")
            f = folder / f"step-{int(meta['step'])}.pt"
            check(f, meta)
            for q in (f, folder / "latest.json"):
                assets[folder.name + "/" + q.name] = q
    archive = path / "partial.tar.gz"
    note = pack(archive, {**assets, "stop.json": path / "stop.json"})
    save(path / "partial.tar.gz.json", note)
    print("Partial only. Keep work directory and logs.", path, flush=True)
