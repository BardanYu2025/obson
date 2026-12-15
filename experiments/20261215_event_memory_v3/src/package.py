"""Standalone immutable release + latest optimizer + serving artifacts, verified out of process."""

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import torch

from .common import DESIGN, ROOT, atomic, release, save_json, sha
from .train import create, recover, save_training, witness, witness_batch


def pack(dst, items, meta):
    manifest = {
        k: {"bytes": src.stat().st_size, "sha256": sha(src)} for k, src in items.items()
    }
    data = json.dumps(manifest, sort_keys=True).encode()
    with atomic(dst) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
            for name, src in items.items():
                if src.is_symlink() or not src.is_file():
                    raise ValueError("Expected regular artifact")
                tar.add(src, arcname=name, recursive=False)
            info = tarfile.TarInfo("members.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return {
        **meta,
        "name": dst.name,
        "sha256": sha(dst),
        "bytes": dst.stat().st_size,
        "members": manifest,
    }


def unpack(path, receipt, folder):
    if path.stat().st_size != receipt["bytes"] or sha(path) != receipt["sha256"]:
        raise ValueError("Bad container")
    with tarfile.open(path, "r:gz") as t:
        names = set()
        for member in t:
            k = member.name
            if (
                not member.isfile()
                or k in names
                or Path(k).is_absolute()
                or ".." in Path(k).parts
                or str(Path(k)) != k
                or (k != "members.json" and k not in receipt["members"])
            ):
                raise ValueError("Unsafe or unexpected file")
            names.add(k)
            out = folder / k
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as f:
                shutil.copyfileobj(t.extractfile(member), f)
            if k != "members.json" and sha(out) != receipt["members"][k]["sha256"]:
                raise ValueError("Corrupt member")
        if (
            names != set(receipt["members"]) | {"members.json"}
            or json.loads((folder / "members.json").read_text()) != receipt["members"]
        ):
            raise ValueError("Incomplete artifact")


def restore(folder, device):
    for name, meta in json.loads((folder / "members.json").read_text()).items():
        if sha(folder / name) != meta["sha256"]:
            raise ValueError("Changed artifact")
    ident = json.loads((folder / "run/latest.json").read_text())["identity"]
    plan = json.loads((folder / "plan.json").read_text())
    if release() != plan["identity"]["release"] or ident["plan"] != sha(
        folder / "plan.json"
    ):
        raise ValueError("Incompatible identity")
    net, opt = create(ident["arm"], ident["seed"], device)
    rec = recover(folder / "run", net, opt, ident, device)
    if rec["step"] != DESIGN["updates"]:
        raise ValueError("Not the last step")
    frozen = torch.load(
        folder / "run/witness.pt", map_location="cpu", weights_only=True
    )
    x = {k: v.to(device) for k, v in frozen["input"].items()}
    for pred, ref in zip(witness(net.eval(), x), frozen["output"], strict=True):
        torch.testing.assert_close(pred, ref, rtol=2e-5, atol=2e-5)
    for name, module in [("encoder", net.encoder), ("price", net.decoder)]:
        states = torch.load(
            folder / f"run/{name}.pt", map_location="cpu", weights_only=True
        )
        if name == "encoder":
            if states["arm"] != ident["arm"]:
                raise ValueError("Wrong pooling method")
            states = states["state"]
        if set(states) != set(module.state_dict()):
            raise ValueError("Incomplete serving state")
        for k, v in module.state_dict().items():
            torch.testing.assert_close(v.cpu(), states[k], rtol=0, atol=0)
    from .inference import load_encoder, load_price_head
    from .prices import quotes

    del net, opt, module
    standalone = load_encoder(folder / "run/encoder.pt", device)
    decoder = load_price_head(folder / "run/price.pt", device)
    with (
        torch.no_grad(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        z = standalone(x["x"])
    with torch.no_grad():
        y = quotes(decoder(z)[0], x["anchor"])
        single = quotes(decoder(z[:, -1].contiguous(), root_only=True)[0], x["anchor"])
    torch.testing.assert_close(single.cpu(), frozen["output"][-1], rtol=2e-5, atol=2e-5)
    for actual, expected in zip((z, y), frozen["output"][:2], strict=True):
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-5)
    print(
        "Clean restore OK:",
        ident["arm"],
        ident["seed"],
        "optimizer, memory, single/full prices and questions",
        flush=True,
    )


def export(folder, net, sampler, device):
    work = folder.parent
    download = work / "download"
    download.mkdir(exist_ok=True)
    path = download / (folder.name + ".tar.gz")
    marker = download / (path.name + ".json")
    rec = json.loads((folder / "latest.json").read_text())
    if marker.exists():
        old = json.loads(marker.read_text())
        if (
            old["checkpoint"] == rec["sha256"]
            and sha(path) == old["sha256"]
            and old["clean_restore"]
        ):
            return old
        raise ValueError("Refusing to replace a different export")
    if shutil.disk_usage(work).free < 4 * 2**30:
        raise OSError("Need 4 GiB for export and clean restore")
    sample = witness_batch(sampler, device)
    save_training(
        folder / "witness.pt",
        dict(
            input={k: v.cpu() for k, v in sample.items()}, output=witness(net, sample)
        ),
    )
    save_training(
        folder / "encoder.pt", dict(arm=net.encoder.arm, state=net.encoder.state_dict())
    )
    save_training(folder / "price.pt", net.decoder.state_dict())
    names = json.loads((ROOT / "release.json").read_text())["files"]
    items = {"experiment/" + k: ROOT / k for k in [*names, "release.json"]}
    items.update(
        {key: work / key for key in ["plan.json", "plan-receipt.json", "source.json"]}
    )
    for name in [
        "latest.json",
        rec["file"],
        "witness.pt",
        "encoder.pt",
        "price.pt",
        "steps.jsonl",
        "diagnostics.json",
    ]:
        items["run/" + name] = folder / name
    for f in (folder / "dev").iterdir():
        if not f.name.startswith("."):
            items["dev/" + f.name] = f
    receipt = pack(path, items, {"checkpoint": rec["sha256"], "step": rec["step"]})
    with tempfile.TemporaryDirectory(dir=work) as fresh:
        root = Path(fresh).resolve()
        unpack(path, receipt, root)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "src.cli",
                "restore",
                "--directory",
                str(root),
            ],
            cwd=root / "experiment",
            env=env,
            check=True,
        )
    receipt["clean_restore"] = True
    save_json(marker, receipt)
    print("Exported", path, receipt["sha256"], flush=True)
    return receipt


def review(work, names, supplemental):
    items = {
        k: work / k
        for k in ["plan.json", "plan-receipt.json", "source.json", "decision.json"]
    }
    items.update({k: work / k for k in supplemental})
    items["release.json"] = ROOT / "release.json"
    for name in names:
        items[name + "/receipt.json"] = work / "download" / (name + ".tar.gz.json")
        for file in ["diagnostics.json", "steps.jsonl", "latest.json"]:
            items[name + "/" + file] = work / name / file
        for path in (work / name / "dev").iterdir():
            if not path.name.startswith(".") and not path.name.endswith("-vectors.npz"):
                items[name + "/" + path.name] = path
    dest = work / "download/development-review.tar.gz"
    receipt = pack(dest, items, {"stage": "development", "contains_weights": False})
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        unpack(dest, receipt, Path(tmp))
    save_json(dest.with_suffix(".gz.json"), receipt)
    print("Review package", dest, receipt["sha256"], flush=True)
