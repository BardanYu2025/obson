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
from .budget import training_steps
from .prices import quotes


def witness(net, x, anchor):
    with torch.no_grad():
        with torch.autocast(
            device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
        ):
            z = net.encoder(x).float()
            fields = net.decode(z)
        out = quotes(fields, anchor)
    return z.cpu(), out.cpu()


@torch.no_grad()
def auxiliary_witness(net, x):
    from .joint import mask_inputs

    hidden = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
    hidden[:, 200:208] = True
    with torch.autocast(
        device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
    ):
        clean = net.encoder(x)
        masked = net.encoder(mask_inputs(x, hidden))
        return {
            "masked_state": masked.cpu(),
            "masked_fields": net.decode(masked).cpu(),
            "difference_fields": net.difference(masked - clean).cpu(),
            "similarity_projection": net.similarity(clean).cpu(),
        }


def restore(directory):
    p = Path(directory)
    receipt = json.loads((p / "members.json").read_text())
    for name, member in receipt.items():
        if (p / name).stat().st_size != member["bytes"] or sha(p / name) != member[
            "sha256"
        ]:
            raise ValueError(f"Restore digest mismatch: {name}")
    from .common import release
    from .runtime import device_setup
    import torch

    ck = torch.load(p / "checkpoint.pt", map_location="cpu", weights_only=True)
    if release() != ck["identity"]["release"] or ck["step"] != training_steps(
        ck["identity"]
    ):
        raise ValueError("Unexpected package checkpoint")
    plan = json.loads((p / "plan.json").read_text())
    if (
        sha(p / "plan.json") != ck["identity"]["plan_sha256"]
        or plan["training_steps"] != ck["step"]
    ):
        raise ValueError("Restored plan does not match this checkpoint")
    if "continuation_sha256" in ck["identity"]:
        record = json.loads((p / "continuation.json").read_text())
        if (
            sha(p / "continuation.json") != ck["identity"]["continuation_sha256"]
            or record["parent"] != ck["identity"]["parent"]
            or record["owner"]["release"] != ck["identity"]["release"]
        ):
            raise ValueError("Restored continuation does not match checkpoint")
    if "loss_balance_sha256" in ck["identity"]:
        balance = json.loads((p / "loss-balance.json").read_text())
        if (
            sha(p / "loss-balance.json") != ck["identity"]["loss_balance_sha256"]
            or balance["weights"] != ck["identity"]["loss_weights"]
        ):
            raise ValueError(
                "Restored loss weights differ from the common frozen calibration"
            )
    dev = device_setup()
    net = (
        Learner(
            arm=ck["identity"].get("arm", "local"),
            loss_weights=ck["identity"].get("loss_weights"),
        )
        .to(dev)
        .eval()
    )
    net.load_state_dict(ck["model"])
    if "loss_weights" in ck["identity"]:
        torch.testing.assert_close(
            net.loss_weights.cpu(),
            torch.tensor(ck["identity"]["loss_weights"]),
            rtol=0,
            atol=0,
        )
    opt = torch.optim.AdamW(net.parameters())
    opt.load_state_dict(ck["optimizer"])
    if len(opt.state) != sum(1 for _ in net.parameters()) or any(
        int(v["step"]) != ck["step"] for v in opt.state.values()
    ):
        raise ValueError("Resumable optimizer state incomplete")
    w = torch.load(p / "witness.pt", weights_only=True, map_location="cpu")
    z, price = witness(net, w["input"].to(dev), w["anchor"].to(dev))
    torch.testing.assert_close(z, w["z"], rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(price, w["price"], rtol=2e-6, atol=2e-6)
    actual_aux = auxiliary_witness(net, w["input"].to(dev))
    for key, expected in w["auxiliary"].items():
        torch.testing.assert_close(actual_aux[key], expected, rtol=2e-5, atol=2e-5)
    print(
        f"Clean process restored optimizer, {z.shape[-1]} coordinates and {price.shape[-2]} OHLC bars",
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
            "witness.pt": folder / "witness.pt",
            "preflight.json": preflight,
            "plan.json": folder.parent / "plan.json",
            "wall-clock.json": folder.parent / "wall-clock.json",
            "fit-control.json": folder.parent / "fit-control.json",
            "qualification.json": folder.parent / "qualification.json",
        }
    )
    for name in ("loss-balance.json", "initialization-plan.json", "continuation.json"):
        if (folder.parent / name).is_file():
            members[name] = folder.parent / name
    if (folder / "initialization.json").is_file():
        members["initialization.json"] = folder / "initialization.json"
    for section in ("gradients", "fit", "traces", "tasks"):
        for file in sorted((folder / section).glob("*")):
            members[section + "/" + file.name] = file
    for file in sorted((folder / "development").glob("*")):
        if file.is_file():
            members["development/" + file.name] = file
    if sha(members["checkpoint.pt"]) != meta["sha256"]:
        raise ValueError("Checkpoint no longer matches the selected development run")
    required = 2 * sum(f.stat().st_size for f in members.values()) + 256 * (1 << 20)
    if shutil.disk_usage(download).free < required:
        raise OSError(
            f"Allow {required / 2**30:.2f} GiB for atomic export and clean restoration"
        )
    with tempfile.TemporaryDirectory(dir=download) as tmpdir:
        temp = Path(tmpdir)
        save_json(
            temp / "members.json",
            {
                k: {"sha256": sha(v), "bytes": v.stat().st_size}
                for k, v in members.items()
            },
        )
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
        "plan.json": work / "plan.json",
        "wall-clock.json": work / "wall-clock.json",
        "fit-control.json": work / "fit-control.json",
        "qualification.json": work / "qualification.json",
        "release.json": ROOT / "release.json",
    }
    if (work / "loss-balance.json").is_file():
        files["loss-balance.json"] = work / "loss-balance.json"
    if (work / "initialization-plan.json").is_file():
        files["initialization-plan.json"] = work / "initialization-plan.json"
    if (work / "continuation.json").is_file():
        files["continuation.json"] = work / "continuation.json"
    for seed in DESIGN["seeds"]:
        if split == "development":
            for section in ("fit", "gradients", "traces", "tasks"):
                for file in sorted((work / f"seed-{seed}" / section).glob("*")):
                    files[f"seed-{seed}/{section}/" + file.name] = file
            initial = work / f"seed-{seed}" / "initialization.json"
            if initial.is_file():
                files[f"seed-{seed}/initialization.json"] = initial
        for file in sorted((work / f"seed-{seed}" / split).glob("*")):
            if file.is_file():
                files[f"seed-{seed}/" + file.name] = file
    receipt = folder / (path.name + ".json")
    digests = {name: sha(file) for name, file in files.items()}
    if receipt.is_file():
        old = json.loads(receipt.read_text())
        if old["members"] != digests or old["sha256"] != sha(path):
            raise ValueError("Existing review package or source evidence changed")
        return
    with atomic(path) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
            for name, file in files.items():
                tar.add(file, arcname=name, recursive=False)
    save_json(
        folder / (path.name + ".json"),
        {
            "sha256": sha(path),
            "bytes": path.stat().st_size,
            "file": path.name,
            "members": digests,
        },
    )
    print("Review package", path, flush=True)
