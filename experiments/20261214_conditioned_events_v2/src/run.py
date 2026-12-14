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
from .probe import fit, Reader, panel
from .evaluation import evaluate, decide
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
    if seal["id"] != "20261214_conditioned_events_v2":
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


def worker(name, path, source, cfg, meta, restore):
    from .evaluation import collect

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    net, _ = load_parent(source / (name + ".pt"), name, meta, cfg)
    torch.manual_seed(meta["seed"])
    blank = Memory("split", cfg["width"]).eval().requires_grad_(False)
    if fingerprint(blank) != meta["initial"]:
        raise ValueError("missing untrained match")
    seed, n = cfg["previous"]
    x = window(generate(seed, 0, n, "variable", length=576))
    z = Anchored(net, True).encode(x, origins(seed, n))
    if tensor_digest(z) != meta["state_sha"]:
        raise ValueError("anchored bridge mismatch")
    report = dict(heads={}, panels={})
    models = {}
    for role, parent in [("trained", net), ("initial", blank)]:
        codec = Anchored(parent, True)
        f = path / (name + "-" + role + ".pt")
        if restore:
            state = torch.load(f, map_location="cpu", weights_only=True)
            reader = Reader().eval().requires_grad_(False)
            reader.load_state_dict(state["model"], strict=True)
            opt = torch.optim.AdamW(
                reader.parameters(), lr=cfg["train"]["lr"], weight_decay=0.0
            )
            opt.load_state_dict(state["optimizer"])
            if len(opt.state) != len(list(reader.parameters())) or not all(
                v["step"].item() == cfg["train"]["updates"] for v in opt.state.values()
            ):
                raise ValueError("optimizer")
            if (
                state["role"] != role
                or state["parent"] != fingerprint(parent)
                or state["plan"] != cfg["train"]
            ):
                raise ValueError("checkpoint source")
            trace = state["trace"]
        else:
            reader, opt, trace = fit(codec, cfg["train"])
            torch.save(
                dict(
                    parent=fingerprint(parent),
                    role=role,
                    plan=cfg["train"],
                    model=reader.state_dict(),
                    optimizer=opt,
                    trace=trace,
                ),
                f,
            )
        if len(trace) != cfg["train"]["updates"] or not np.isfinite(trace).all():
            raise ValueError("training trace")
        report["heads"][role] = dict(
            weights=sha(f),
            parameters=sum(t.numel() for t in reader.parameters()),
            digest=fingerprint(reader),
            first64=float(np.mean(trace[:64])),
            last64=float(np.mean(trace[-64:])),
        )
        models[role] = codec, reader
        print("restored" if restore else "trained", name, role, flush=True)
    for kind, stream in cfg["panels"].items():
        batch = panel(kind, stream, cfg["n"])
        row = dict(
            inputs=array_hash(batch), gap=int(np.diff(batch["start"].ravel()).min())
        )
        hashes = []
        for label, h in cfg["test"].items():
            a = collect(*models["trained"], batch, h, True)
            b = collect(*models["initial"], batch, h, False)
            hashes.append([array_hash({"z": d["state"]}) for d in (a, b)])
            evidence = {
                **{
                    "main_" + k: np.packbits(v, axis=-1)
                    for k, v in a.items()
                    if k != "state"
                },
                **{
                    "control_" + k: np.packbits(v, axis=-1)
                    for k, v in b.items()
                    if k != "state"
                },
            }
            witness = path / (name + "-" + kind + "-" + label + ".npz")
            if not restore:
                np.savez_compressed(witness, **evidence)
            with np.load(witness, allow_pickle=False) as saved:
                if array_hash(saved) != array_hash(evidence):
                    raise ValueError("bad evidence")
            row[label] = dict(evidence=sha(witness), **evaluate(a, b, cfg))
        if hashes[0] != hashes[1]:
            raise ValueError("memory varies with question")
        row["state_hashes"] = hashes[0]
        report["panels"][kind] = row
    if fingerprint(net) != meta["final"] or fingerprint(blank) != meta["initial"]:
        raise ValueError("trunk updated")
    return report


def matrix(path, source, cfg, parents, restore):
    if sorted(parents) != sorted(cfg["sources"]) or len(parents) != 2:
        raise ValueError("sources")
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        jobs = {
            n: pool.submit(worker, n, path, source, cfg, m, restore)
            for n, m in parents.items()
        }
        rows = {k: v.result() for k, v in jobs.items()}
    for kind in cfg["panels"]:
        if len({v["panels"][kind]["inputs"] for v in rows.values()}) != 1:
            raise ValueError("unmatched queries")
    return dict(rows=rows, decision=decide(rows))


def package(path, source, parents):
    dest = path / "events.tar.gz"
    with tarfile.open(dest, "x:gz", compresslevel=1) as tar:
        for rel in [*read(ROOT / "release.json")["files"], "release.json"]:
            tar.add(ROOT / rel, arcname=rel)
        for name in parents:
            tar.add(source / (name + ".pt"), arcname="parents/" + name + ".pt")
        for f in sorted(path.iterdir()):
            if f.suffix in (".pt", ".json", ".npz"):
                tar.add(f, arcname="runs/recovered/" + f.name)
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        env = dict(os.environ, PYTHONPATH=tmp, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, "-m", "src.run", "--restore"],
            env=env,
            check=True,
            cwd=tmp,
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
    streams = [*cfg["panels"].values(), cfg["train"]["seed"], cfg["previous"][0]]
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
    print("Two frozen synthetic checkpoints verified", flush=True)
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
