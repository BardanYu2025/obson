"""Only frozen local synthetic checkpoints and synthetic paths."""

import sys
import pathlib
import os
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import subprocess
import argparse
import tarfile
import tempfile
import torch
import numpy as np

from .data import generate, window
from .cases import build, support
from .retrieve import assess, decide, blank_model
from .model import Memory
from .layout import Anchored, origins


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
    if seal["id"] != "20261214_disjoint_retrieval_v1":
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


def fingerprint(net):
    return tensor_digest(*net.state_dict().values())


def load_parent(path, name, meta, cfg):
    if sha(path) != meta["weights"]:
        raise ValueError("incorrect parent file")
    parent = torch.load(path, map_location="cpu", weights_only=True)
    if parent["name"] != name or parent["steps"] != cfg["steps"]:
        raise ValueError("parent identity")
    net = Memory(name.split("-")[1], cfg["width"])
    net.load_state_dict(parent["model"], strict=True)
    if fingerprint(net) != meta["final"]:
        raise ValueError("parameter hash mismatch")
    return net.eval().requires_grad_(False), parent["readers"]


def array_hash(values):
    h = hashlib.sha256()
    for k, v in sorted(values.items()):
        h.update(k.encode())
        h.update(v.tobytes())
    return h.hexdigest()


def make_panels(folder, cfg):
    evidence = {}
    for kind in cfg["panels"]:
        batch = build(kind, cfg)
        np.savez(folder / (kind + ".npz"), **batch)
        spread = np.ptp(batch["summary"][:, 1:], axis=1)
        a = batch["answer"]
        evidence[kind] = dict(
            hash=array_hash(batch),
            labels=batch["labels"].tolist(),
            answer=a.tolist(),
            min_start_separation=int(np.diff(np.sort(batch["start"].ravel())).min()),
            max_summary_range=spread.max(0).tolist(),
            first_example={k: v[0].tolist() for k, v in batch.items()},
        )
    return evidence


@torch.no_grad()
def worker(name, path, source, folder, cfg, meta, restore):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    net, _ = load_parent(source / (name + ".pt"), name, meta, cfg)
    blank = blank_model(meta, cfg)
    if fingerprint(blank) != meta["initial"]:
        raise RuntimeError("wrong initial control")
    seed, n = cfg["previous"]
    x = window(generate(seed, 0, n, "variable", length=576))
    z = Anchored(net, True).encode(x, origins(seed, n))
    if tensor_digest(z) != meta["state_sha"]:
        raise ValueError("earlier stored rows not identical")
    panels = {}
    for kind in cfg["panels"]:
        with np.load(folder / (kind + ".npz"), allow_pickle=False) as arrays:
            batch = {k: arrays[k] for k in arrays.files}
        panels[kind] = dict(
            inputs=array_hash(batch), **assess(net, blank, batch, kind, cfg)
        )
    if fingerprint(net) != meta["final"] or fingerprint(blank) != meta["initial"]:
        raise ValueError("frozen model changed")
    f = path / (name + ".json")
    if restore:
        if read(f) != panels:
            raise ValueError("recovered ranking mismatch")
    else:
        save(f, panels)
    print("replayed" if restore else "evaluated", name, flush=True)
    return {
        k: {a: b for a, b in v.items() if a not in ("scores", "shifted")}
        for k, v in panels.items()
    }


def matrix(path, source, cfg, parents, restore):
    pilot = support(cfg)
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        folder = pathlib.Path(tmp)
        cases = make_panels(folder, cfg)
        with ProcessPoolExecutor(
            max_workers=4, mp_context=get_context("spawn")
        ) as pool:
            jobs = {
                n: pool.submit(worker, n, path, source, folder, cfg, m, restore)
                for n, m in parents.items()
            }
            rows = {k: v.result() for k, v in jobs.items()}
    for item in rows.values():
        for k, rec in item.items():
            if cases[k]["hash"] != rec["inputs"]:
                raise ValueError("input mismatch")
    return dict(
        rows=rows,
        pilot=pilot,
        decision=decide(rows, cfg),
        cases=cases,
        digests={n: sha(path / (n + ".json")) for n in rows},
    )


def package(path, source, parents):
    dest = path / "retrieval.tar.gz"
    with tarfile.open(dest, "x:gz", compresslevel=1) as tar:
        for rel in [*read(ROOT / "release.json")["files"], "release.json"]:
            tar.add(ROOT / rel, arcname=rel)
        for name in parents:
            tar.add(source / (name + ".pt"), arcname="parents/" + name + ".pt")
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
        if ok["sources"] != len(parents):
            raise RuntimeError("partial restore")
    return dict(name=dest.name, bytes=dest.stat().st_size, sha256=sha(dest), restore=ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--id", default="primary")
    parser.add_argument("--parents", type=pathlib.Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    release = sealed()
    cfg = read(ROOT / "configs/design.json")
    parents = read(ROOT / "configs/parents.json")
    streams = [*cfg["panels"].values(), cfg["design"][0], cfg["previous"][0]]
    if len(set(streams)) != len(streams):
        raise ValueError("overlapping streams")
    if args.restore:
        path = ROOT / "runs/recovered"
        ref = read(path / "summary.json")
        if (
            ref["release"] != release
            or matrix(path, ROOT / "parents", cfg, parents, True) != ref["matrix"]
        ):
            raise ValueError("restore mismatch")
        save(
            path / "restored.json",
            dict(sources=len(parents), exact_scores=True, release=release),
        )
        return
    if args.parents is None or not args.id.isidentifier():
        raise ValueError("missing source or invalid run")
    rev = git_id()
    source = args.parents.resolve(strict=True)
    if any(sha(source / (k + ".pt")) != v["weights"] for k, v in parents.items()):
        raise ValueError("invalid synthetic weights")
    path = ROOT / "runs" / args.id
    path.mkdir(parents=True, exist_ok=False)
    print("Four frozen synthetic checkpoints verified", flush=True)
    result = dict(
        commit=rev,
        release=release,
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        matrix=matrix(path, source, cfg, parents, False),
    )
    save(path / "summary.json", result)
    receipt = package(path, source, parents)
    save(path / "receipt.json", receipt)
    print("Verified", receipt, flush=True)


if __name__ == "__main__":
    main()
