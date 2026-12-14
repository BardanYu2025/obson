"""Only synthetic runs are supported. All tensors for scoring are evaluated on CPU."""

import sys
import pathlib
import os
import json
import hashlib
import time
import subprocess
import argparse
import tarfile
import tempfile
import torch
import numpy as np
from .fit import train, init, check_speed, fingerprint
from .judge import evaluate, summarize_gradients
from .offsets import across_windows
from .decision import decision
from .fresh import fresh
from .signals import make, pack
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

ROOT = pathlib.Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    tmp = p.with_suffix(".writing")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    tmp.replace(p)


def sealed():
    seal = read(ROOT / "release.json")
    if seal["id"] != "20261214_learned_basis_v1":
        raise ValueError("Wrong release")
    for rel, h in seal["files"].items():
        if sha(ROOT / rel) != h:
            raise ValueError(rel)
    files = {
        p.relative_to(ROOT).as_posix()
        for folder in ["src", "tests", "configs"]
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if files - set(seal["files"]):
        raise ValueError("Unlisted release content")
    if torch.__version__.split("+")[0] != "2.8.0" or np.__version__ != "2.3.3":
        raise ValueError("Dependency mismatch")
    return sha(ROOT / "release.json")


def git_id():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode().strip()

    rev = git("log", "-1", "--format=%H", "--", "release.json")
    if not rev:
        raise RuntimeError("Missing release commit")
    git("merge-base", "--is-ancestor", rev, "refs/remotes/origin/codex/babel-next")
    if (
        git("show", rev + ":experiments/" + ROOT.name + "/release.json")
        != (ROOT / "release.json").read_text().strip()
    ):
        raise RuntimeError("Release differs from committed version")
    return rev


def replay(checkpoint, cfg):
    s = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net, teacher, opt = init(s["seed"], "cpu", cfg, s["arm"].split("_")[0])
    net.load_state_dict(s["model"], strict=True)
    teacher.load_state_dict(s["teacher"], strict=True)
    opt.load_state_dict(s["optimizer"])
    if s["step"] != cfg["steps"]:
        raise ValueError("Unexpected step")
    return (
        fingerprint(net),
        evaluate(net, cfg),
        across_windows(net, cfg),
        fresh(net, cfg),
    )


def package(path, cfg, report):
    # Include all precommitted code and re-score the exported checkpoints in a fresh process.
    dest = path / "synthetic.tar.gz"
    with tarfile.open(dest, "x:gz", compresslevel=1) as tar:
        for rel in [*read(ROOT / "release.json")["files"], "release.json"]:
            tar.add(ROOT / rel, arcname=rel)
        for p in sorted(path.glob("*.pt")):
            tar.add(p, arcname="runs/recovered/" + p.name)
        tar.add(report, arcname="runs/recovered/summary.json")
    with tempfile.TemporaryDirectory(dir=path) as folder:
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(folder, filter="data")
        env = dict(os.environ, PYTHONPATH=folder, PYTHONDONTWRITEBYTECODE="1")
        script = pathlib.Path(folder) / "src/run.py"
        subprocess.run(
            [sys.executable, "-m", "src.run", "--restore"],
            env=env,
            check=True,
            cwd=ROOT.parents[1],
        )
        ok = read(script.parents[1] / "runs/recovered/restored.json")
        if ok["runs"] != len(cfg["seeds"]) * len(cfg["arms"]):
            raise ValueError("restore incomplete")
    return dict(name=dest.name, sha256=sha(dest), bytes=dest.stat().st_size, replay=ok)


@torch.no_grad()
def paired(seed, cfg):
    p, _, idx, _ = pack(*make(81762, 1, 16))
    zero, _, _ = init(seed, "cpu", cfg, "static")
    base = fingerprint(zero, True)
    z = zero.enc(p)
    q, loc = zero.query(z, idx)
    for scheme in ("channel", "band", "both"):
        other, _, _ = init(seed, "cpu", cfg, scheme)
        v = other.enc(p)
        u, pos = other.query(v, idx)
        if fingerprint(other, True) != base or not all(
            torch.equal(x, y) for x, y in [(z, v), (q, u), (loc, pos)]
        ):
            raise ArithmeticError("Unpaired initial output")
    return base, zero


def matrix_seed(seed, path, cfg, device, recipe):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    blocks = {}
    base, zero = paired(seed, cfg)
    if recipe == "replay":
        blocks["static_initial"] = dict(
            initial=base, metrics=evaluate(zero, cfg), matched_outputs=True
        )
    for arm in cfg["arms"]:
        if not arm.endswith("_" + recipe):
            continue
        now = time.monotonic()
        net, record, state = train(seed, arm, cfg, device)
        if record["initial"] != base:
            raise ValueError("Unpaired initialization")
        checkpoint = path / f"{seed}-{arm}.pt"
        torch.save(state, checkpoint)
        record.update(
            weights=sha(checkpoint),
            metrics=evaluate(net.cpu(), cfg),
            offsets=across_windows(net, cfg),
            fresh=fresh(net, cfg),
            gradient=summarize_gradients(record["audit"], cfg),
            seconds=time.monotonic() - now,
        )
        save(path / f"{seed}-{arm}.json", record)
        blocks[arm] = record
        print("completed", seed, arm, round(record["seconds"], 2), flush=True)

    return blocks


def verify_one(path, cfg, seed, arm):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    item = read(path.parent / "summary.json")["runs"][str(seed)][arm]
    if sha(path) != item["weights"]:
        raise ValueError("Wrong checkpoint")
    h, metric, extra, untagged = replay(path, cfg)
    if (
        h != item["final"]
        or metric != item["metrics"]
        or extra != item["offsets"]
        or untagged != item["fresh"]
    ):
        raise ValueError(f"Replay mismatch {seed} {arm}")
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--id", default="primary")
    arg = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    release = sealed()
    cfg = read(ROOT / "configs/design.json")
    if arg.restore:
        run = ROOT / "runs/recovered"
        results = read(run / "summary.json")
        if results["release"] != release:
            raise ValueError("Wrong source")
        if results["device"]["chosen"] == "cpu":
            torch.use_deterministic_algorithms(True)
        with ProcessPoolExecutor(
            max_workers=4, mp_context=get_context("spawn")
        ) as pool:
            jobs = [
                pool.submit(verify_one, run / f"{seed}-{arm}.pt", cfg, seed, arm)
                for seed in cfg["seeds"]
                for arm in cfg["arms"]
            ]
            count = sum(job.result() for job in jobs)
        if decision(results["runs"], cfg) != results["decision"]:
            raise ValueError("Decision mismatch")
        save(
            run / "restored.json", dict(runs=count, exact_metrics=True, release=release)
        )
        print("Recovered", count, "checkpoints and reproduced all scores", flush=True)
        return
    if not arg.id.isidentifier():
        raise ValueError("Unsafe run name")
    rev = git_id()
    path = ROOT / "runs" / arg.id
    path.mkdir(parents=True, exist_ok=False)
    sel = check_speed(cfg)
    device = sel["chosen"]
    print(sel, flush=True)
    data = dict(
        release=release,
        commit=rev,
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        device=sel,
        runs={},
    )
    if device != "cpu":
        raise RuntimeError("Fixed CPU comparison required")
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = [
            (str(seed), pool.submit(matrix_seed, seed, path, cfg, device, recipe))
            for seed in cfg["seeds"]
            for recipe in ("replay", "balanced")
        ]
        for key, job in jobs:
            data["runs"].setdefault(key, {}).update(job.result())
    for batch in data["runs"].values():
        if set(batch) != set(cfg["arms"]) | {"static_initial"}:
            raise RuntimeError("Missing arm")
    if (
        len(
            {
                v["exposure"]
                for b in data["runs"].values()
                for k, v in b.items()
                if not k.endswith("_initial")
            }
        )
        != 1
    ):
        raise ValueError("Training exposure mismatch")
    data["decision"] = decision(data["runs"], cfg)
    summary = path / "summary.json"
    save(summary, data)
    receipt = package(path, cfg, summary)
    save(path / "receipt.json", receipt)
    print("Verified", receipt, flush=True)


if __name__ == "__main__":
    main()
