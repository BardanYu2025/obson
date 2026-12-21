"""Atomic matrix checkpoints, self-contained export and fresh-process replay."""

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch

from .guards import witness
from .identity import ROOT, atomic, check, read, save, sha
from .learner import Study
from .parents import frozen


def stamp(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def tensor_file(file, items):
    with atomic(file) as p:
        with p.open("wb") as f:
            torch.save(items, f)


def arrays(file, items):
    with atomic(file) as p:
        with p.open("wb") as f:
            np.savez_compressed(f, **items)


def bundle(dest, entries):
    if len(set(entries)) != len(entries):
        raise ValueError("duplicate member")
    with atomic(dest) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=3) as stream:
            for name, p in sorted(entries.items()):
                if not p.is_file() or p.is_symlink():
                    raise ValueError(str(p))
                stream.add(p, arcname=name, recursive=False)
    receipt = dict(name=dest.name, **stamp(dest))
    save(Path(str(dest) + ".json"), receipt)
    return receipt


def unpack(file, folder):
    check(file, read(Path(str(file) + ".json")))
    with tarfile.open(file, "r:gz") as tar:
        seen = set()
        for m in tar:
            if (
                not m.isfile()
                or m.name in seen
                or folder not in (folder / m.name).resolve().parents
            ):
                raise ValueError(m.name)
            seen.add(m.name)
            dest = folder / m.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out:
                out.write(tar.extractfile(m).read())


def checkpoint(folder, m, token):
    state = m.state()
    file = folder / f"step-{m.step}.pt"
    tensor_file(file, dict(token=token, state=state))
    save(
        folder / "latest.json",
        dict(step=m.step, token=token, file=file.name, **stamp(file)),
    )


def restore(folder, parent, device, token):
    model = Study(parent["seed"], frozen(parent, device), device)
    if not (folder / "latest.json").exists():
        if any(folder.glob("step-*.pt")):
            raise ValueError("orphan checkpoint")
        return model
    r = read(folder / "latest.json")
    assert r["token"] == token and r["file"] == f"step-{r['step']}.pt"
    file = folder / r["file"]
    check(file, r)
    obj = torch.load(file, weights_only=True, map_location="cpu")
    assert obj["token"] == token
    model.load(obj["state"])
    assert model.step == r["step"]
    return model


def export(work, folder, dest, parent, m, example, pilot=False, synthetic=False):
    x, mask = example
    example = dict(
        x=x.cpu(),
        mask=mask.cpu(),
        expected=witness(m, x, mask),
        pilot=pilot,
        seed=m.seed,
    )
    if pilot:
        m.advance(x, mask)
        example["next"] = m.hashes()
    tensor_file(folder / "sample.pt", example)
    tensor_file(folder / "parent-A.pt", parent)
    entries = {
        "experiment/" + k: ROOT / k
        for k in [*read(ROOT / "release.json")["files"], "release.json"]
    }
    for k in ["plan.json", "plan-receipt.json", "addresses.npz"]:
        entries[k] = work / k
    for k in [
        "sample.pt",
        "parent-A.pt",
        "latest.json",
        read(folder / "latest.json")["file"],
    ] + ([] if pilot else ["metrics.json", "evidence.npz", "curve.json"]):
        entries["state/" + k] = folder / k
    save(folder / "manifest.json", {k: stamp(p) for k, p in entries.items()})
    entries["manifest.json"] = folder / "manifest.json"
    receipt = bundle(dest, entries)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        path = Path(tmp).resolve()
        unpack(dest, path)
        env = {
            k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")
        }
        args = [sys.executable, "-B", "-m", "src.replay", str(path)]
        if synthetic:
            args.append("synthetic")
        subprocess.run(args, cwd=path / "experiment", env=env, check=True)
    save(folder / "replayed.json", receipt)
    return receipt
