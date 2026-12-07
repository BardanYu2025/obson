"""Assemble standalone source + learned weights + resumable optimizer + evidence."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import torch
from .common import DESIGN, ROOT, atomic, save_json, sha
from .model import Learner
from .readout import load_reader_states, quotes
from .evaluate import read_modules


def witness(net, readers, x, anchor):
    with torch.no_grad():
        with torch.autocast(
            device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
        ):
            z = net.encoder(x).float()
        out = quotes(readers["state"](z), anchor)
    return z.cpu(), out.cpu()


def restore(directory):
    p = Path(directory)
    receipt = json.loads((p / "members.json").read_text())
    for name, digest in receipt.items():
        if sha(p / name) != digest:
            raise ValueError(f"Restore digest mismatch: {name}")
    from .common import release
    from .runtime import device_setup
    import torch

    ck = torch.load(p / "checkpoint.pt", map_location="cpu", weights_only=True)
    if release() != ck["identity"]["release"] or ck["step"] != DESIGN["updates"]:
        raise ValueError("Unexpected package checkpoint")
    dev = device_setup()
    net = Learner().to(dev).eval()
    net.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(net.parameters())
    opt.load_state_dict(ck["optimizer"])
    if len(opt.state) != sum(1 for _ in net.parameters()) or any(
        int(v["step"]) != ck["step"] for v in opt.state.values()
    ):
        raise ValueError("Resumable optimizer state incomplete")
    readers = read_modules(
        load_reader_states(p / "readers.pt", receipt["checkpoint.pt"]), dev
    )
    w = torch.load(p / "witness.pt", weights_only=True, map_location="cpu")
    z, price = witness(net, readers, w["input"].to(dev), w["anchor"].to(dev))
    torch.testing.assert_close(z, w["z"], rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(price, w["price"], rtol=2e-6, atol=2e-6)
    print(
        "Clean process restored optimizer, 768 coordinates and 512 OHLC bars",
        flush=True,
    )


def export(folder, download, preflight):
    download.mkdir(exist_ok=True, parents=True)
    meta = json.loads((folder / "latest.json").read_text())
    path = download / (folder.name + ".tar.gz")
    receipt = download / (path.name + ".json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["checkpoint"] == meta["sha256"] and old["sha256"] == sha(path):
            return
        raise ValueError("Existing export identity mismatch")
    seal = json.loads((ROOT / "release.json").read_text())
    members = {
        "experiment/" + name: ROOT / name for name in [*seal["files"], "release.json"]
    }
    members.update(
        {
            "checkpoint.pt": folder / meta["file"],
            "readers.pt": folder / "readers.pt",
            "witness.pt": folder / "witness.pt",
            "preflight.json": preflight,
            "qualification.json": folder.parent / "qualification.json",
        }
    )
    for file in sorted((folder / "gradients").glob("*.json")):
        members["gradients/" + file.name] = file
    for file in sorted((folder / "development").glob("*")):
        if file.is_file():
            members["development/" + file.name] = file
    with tempfile.TemporaryDirectory(dir=download) as tmpdir:
        temp = Path(tmpdir)
        save_json(temp / "members.json", {k: sha(v) for k, v in members.items()})
        members["members.json"] = temp / "members.json"
        with atomic(path) as tmp:
            with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
                for key, file in members.items():
                    tar.add(file, arcname=key, recursive=False)
            with tarfile.open(tmp, "r:gz") as tar:
                for member in tar:
                    if member.name not in members or not member.isfile():
                        raise ValueError("Unexpected archive member")
                    target = temp / "restore" / member.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("wb") as stream:
                        shutil.copyfileobj(tar.extractfile(member), stream)
            base = temp / "restore"
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            subprocess.run(
                [sys.executable, "-m", "src.cli", "restore", "--package", str(base)],
                cwd=base / "experiment",
                env=env,
                check=True,
            )
    save_json(
        receipt,
        {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha(path),
            "checkpoint": meta["sha256"],
            "clean_cuda_restore": True,
            "off_instance_receipt": False,
        },
    )
    print(
        f"Exported and replayed {path} ({path.stat().st_size / 2**20:.0f} MiB)",
        flush=True,
    )


def review_package(work, split, decision):
    folder = work / "download"
    path = folder / f"{split}-review.tar.gz"
    files = {
        "decision.json": decision,
        "preflight.json": work / "preflight.json",
        "qualification.json": work / "qualification.json",
        "release.json": ROOT / "release.json",
    }
    for seed in DESIGN["seeds"]:
        for file in sorted((work / f"seed-{seed}" / split).glob("*")):
            if file.is_file():
                files[f"seed-{seed}/" + file.name] = file
    with atomic(path) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
            for name, file in files.items():
                tar.add(file, arcname=name, recursive=False)
    save_json(
        folder / (path.name + ".json"),
        {"sha256": sha(path), "bytes": path.stat().st_size, "file": path.name},
    )
    print("Review package", path, flush=True)
