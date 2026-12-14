"""Frozen synthetic address diagnostic."""

import sys
import pathlib
import os
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from .readout import load_parent, extract, fingerprint, select, apply
from .data import sample
from .metrics import paired, stats, verdict
import subprocess
import argparse
import tarfile
import tempfile
import torch
import numpy as np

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
    if seal["id"] != "20261214_frozen_address_readout_v1":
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


def tensor_digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def split(cfg, key):
    x, y = sample(*cfg["streams"][key])
    return x, y, tensor_digest(x, y)


@torch.no_grad()
def analyze(net, cfg, heads=None):
    if heads is None:
        x, y, d1 = split(cfg, "calibrate")
        cal = extract(net, x, cfg)
        u, v, d2 = split(cfg, "design")
        dev = extract(net, u, cfg)
        heads, selection = {}, {}
        baseline_features = dev["query"]
        for key in cfg["sources"]:
            heads[key], selection[key] = select(
                cal=cal.pop(key), dev=dev[key], ycal=y, ydev=v, grid=cfg["lambda_grid"]
            )
        # Same development split as regularization selection. Never tune on verify.
        baseline = apply(heads["query"], baseline_features)
        dscore = stats(baseline, v)[0]
        design = dict(
            selection=selection,
            calibration=d1,
            design=d2,
            sensitivity=dict(
                query_f1=dscore["f1"], feasible=dscore["f1"] <= cfg["gates"]["ceiling"]
            ),
        )
        del x, u, v, y, cal, dev, baseline_features
    else:
        design = {}
    inputs, target, identity = split(cfg, "verify")
    stages = extract(net, inputs, cfg)
    scores = {}
    sample0 = {}
    groups = {}
    values = {}
    for k in cfg["sources"]:
        yhat = apply(heads[k], stages.pop(k))
        values[k] = yhat
        scores[k], groups[k] = stats(yhat, target)
        sample0[k] = yhat[0, 3].tolist()
    sample0["truth"] = target[0, 3].tolist()
    controls = dict(
        wrong_address=stats(values["state"].roll(1, 1), target)[0],
        wrong_parent=stats(values["state"].roll(1, 0), target)[0],
        query_wrong_address=stats(values["query"].roll(1, 1), target)[0],
    )
    comparison = paired(groups["state"], groups["query"], cfg)
    # Record each parent once even though it contributes eight addresses.
    traces = torch.stack([groups[k] for k in cfg["sources"]])
    yall = torch.stack([values[k] for k in cfg["sources"]])
    return (
        heads,
        design,
        dict(
            verify=identity,
            scores=scores,
            controls=controls,
            paired=comparison,
            predicted_sha256=tensor_digest(yall),
            sample0=sample0,
            groups=traces.tolist(),
        ),
    )


def worker(path, name, meta, source, cfg, restore):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    net = load_parent(source / name, meta, cfg)
    stem = pathlib.Path(name).stem
    head = path / (stem + ".readers.pt")
    report = path / (stem + ".json")
    if restore:
        expected = read(report)
        if sha(head) != expected["head_sha256"]:
            raise ValueError("reader digest")
        loaded = torch.load(head, map_location="cpu", weights_only=True)
        _, _, stats_out = analyze(net, cfg, loaded)
        if any(expected[k] != v for k, v in stats_out.items()):
            raise ValueError("scores differ")
        result = expected
    else:
        heads, design, stats_out = analyze(net, cfg)
        torch.save(heads, head)
        result = dict(**meta, **design, **stats_out, head_sha256=sha(head))
        save(report, result)
    if fingerprint(net) != meta["final"] or any(
        t.grad is not None for t in net.parameters()
    ):
        raise ValueError("encoder changed")
    print("restored" if restore else "evaluated", stem, flush=True)
    return {k: v for k, v in result.items() if k != "groups"}


def collect(path, source, cfg, parents, restore):
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = {
            name: pool.submit(worker, path, name, meta, source, cfg, restore)
            for name, meta in parents.items()
        }
        rows = {n: j.result() for n, j in jobs.items()}
    for key in ("calibration", "design", "verify"):
        if len({r[key] for r in rows.values()}) != 1:
            raise RuntimeError("different streams")
    if len(set(tuple(c) for c in cfg["streams"].values())) != 3:
        raise ValueError("duplicate streams")
    return dict(rows=rows, decision=verdict(rows, cfg))


def package(path, source, parents):
    dest = path / "frozen-address.tar.gz"
    with tarfile.open(dest, "x:gz", compresslevel=1) as tar:
        for rel in [*read(ROOT / "release.json")["files"], "release.json"]:
            tar.add(ROOT / rel, arcname=rel)
        for name in parents:
            tar.add(source / name, arcname="parents/" + name)
        for f in sorted(path.iterdir()):
            if f.suffix in (".pt", ".json"):
                tar.add(f, arcname="runs/recovered/" + f.name)
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        env = dict(os.environ, PYTHONPATH=tmp, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, "-m", "src.run", "--restore"],
            env=env,
            check=True,
            cwd=ROOT.parents[1],
        )
        ok = read(pathlib.Path(tmp) / "runs/recovered/restored.json")
        if ok["count"] != len(parents):
            raise RuntimeError("partial restore")
    return dict(name=dest.name, bytes=dest.stat().st_size, sha256=sha(dest), restore=ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--id", default="primary")
    parser.add_argument("--parents", type=pathlib.Path)
    args = parser.parse_args()
    rel = sealed()
    cfg = read(ROOT / "configs/design.json")
    if len({k[0] for k in cfg["streams"].values()}) != 3 or cfg["starts"] != list(
        range(0, 512, 64)
    ):
        raise ValueError("invalid protocol")
    parents = read(ROOT / "configs/parents.json")
    if args.restore:
        path = ROOT / "runs/recovered"
        source = ROOT / "parents"
        ref = read(path / "summary.json")
        if ref["release"] != rel:
            raise ValueError("source changed")
        out = collect(path, source, cfg, parents, True)
        if out["rows"] != ref["rows"] or out["decision"] != ref["decision"]:
            raise RuntimeError("restore mismatch")
        save(
            path / "restored.json",
            dict(count=len(parents), exact_scores=True, release=rel),
        )
        return
    if not args.id.isidentifier():
        raise ValueError("unsafe id")
    rev = git_id()
    if args.parents is None:
        raise ValueError("expected --parents")
    source = args.parents.resolve(strict=True)
    if any(sha(source / n) != v["sha256"] for n, v in parents.items()):
        raise ValueError("wrong weights")
    path = ROOT / "runs" / args.id
    path.mkdir(exist_ok=False, parents=True)
    print(
        "Verified", len(parents), "synthetic parents. Zero encoder updates.", flush=True
    )
    out = collect(path, source, cfg, parents, False)
    result = dict(
        commit=rev,
        release=rel,
        python=sys.version,
        numpy=np.__version__,
        torch=torch.__version__,
        **out,
    )
    save(path / "summary.json", result)
    result = package(path, source, parents)
    save(path / "receipt.json", result)
    print("Reproduced all test predictions and verdicts", result, flush=True)


if __name__ == "__main__":
    main()
