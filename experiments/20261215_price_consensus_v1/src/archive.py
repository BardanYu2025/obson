"""Portable serving artifacts. Verify before restoring our own trusted outputs."""

import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import shutil
from pathlib import Path
import torch
from .identity import CFG, ROOT, SOURCE, atomic, check, sha, read, save, release
from .fit import restore, witness
from .frozen import load_frozen


def write_state(path, state):
    with atomic(path) as f:
        torch.save(state, f)


def pack(path, files):
    members = {k: dict(bytes=f.stat().st_size, sha256=sha(f)) for k, f in files.items()}
    with atomic(path) as tmp, tarfile.open(tmp, "w:gz", compresslevel=1) as t:
        for k, f in files.items():
            if f.is_symlink() or not f.is_file():
                raise ValueError("Invalid asset")
            t.add(f, arcname=k, recursive=False)
        z = json.dumps(members, sort_keys=True).encode()
        info = tarfile.TarInfo("members.json")
        info.size = len(z)
        t.addfile(info, io.BytesIO(z))
    return dict(
        name=path.name, bytes=path.stat().st_size, sha256=sha(path), members=members
    )


def unpack(path, receipt, dest):
    check(path, receipt)
    remaining = set(receipt["members"]) | {"members.json"}
    with tarfile.open(path, "r:gz") as tar:
        for m in tar:
            k = m.name
            if (
                not m.isfile()
                or k not in remaining
                or Path(k).is_absolute()
                or ".." in Path(k).parts
                or k != str(Path(k))
            ):
                raise ValueError("Bad member")
            remaining.remove(k)
            f = dest / k
            f.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as s, f.open("xb") as t:
                shutil.copyfileobj(s, t)
            if k != "members.json":
                check(f, receipt["members"][k])
    if remaining or read(dest / "members.json") != receipt["members"]:
        raise ValueError("Bad inventory")


def check_restore(folder, device):
    for k, v in read(folder / "members.json").items():
        check(folder / k, v)
    meta = read(folder / "identity.json")
    if release() != meta["identity"]["release"]:
        raise ValueError("Wrong release")
    seed = meta["seed"]
    for k in ("encoder.pt", "price.pt"):
        check(
            folder / "frozen" / k,
            SOURCE["parents"][f"event-{seed}"]["members"]["run/" + k],
        )
    frozen = load_frozen(folder / "frozen", device)
    checkpoint = torch.load(
        folder / "readout.pt", weights_only=True, map_location="cpu"
    )
    if checkpoint["step"] != CFG["steps"] or meta["identity"]["plan"] != sha(
        folder / "plan.json"
    ):
        raise ValueError("Incomplete final state")
    heads, _ = restore(checkpoint, meta["identity"], device, seed)
    example = torch.load(folder / "example.pt", map_location="cpu", weights_only=True)
    y = witness(frozen, heads, example["x"].to(device))
    for v, t in zip(y, example["outputs"], strict=True):
        torch.testing.assert_close(v, t, rtol=2e-5, atol=2e-5)
    print(
        "Clean process restored frozen state, three readouts and optimizers",
        seed,
        flush=True,
    )


def publish(work, seed, directory, inputs, checkpoint, identity, example):
    dest = work / "download" / f"consensus-{seed}.tar.gz"
    save(directory / "identity.json", dict(seed=seed, identity=identity))
    write_state(directory / "example.pt", example)
    items = {
        f"experiment/{k}": ROOT / k
        for k in [*read(ROOT / "release.json")["files"], "release.json"]
    }
    items.update({f"frozen/{k}": inputs / k for k in ("encoder.pt", "price.pt")})
    items.update(
        {
            q.name: q
            for q in [
                work / "plan.json",
                directory / "identity.json",
                directory / "example.pt",
            ]
        }
    )
    items["readout.pt"] = checkpoint
    items.update(
        {
            "reports/" + q.name: q
            for q in (directory / "reports").iterdir()
            if not q.name.startswith(".")
        }
    )
    receipt = pack(dest, items)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp).resolve()
        unpack(dest, receipt, root)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        subprocess.run(
            [sys.executable, "-B", "-m", "src.cli", "restore", str(root)],
            cwd=root / "experiment",
            env=env,
            check=True,
        )
    receipt.update(seed=seed, clean_restore=True, checkpoint=sha(checkpoint))
    save(Path(str(dest) + ".json"), receipt)
    print("Exported", dest, receipt["sha256"], flush=True)
    return receipt


def review(work, results):
    from .score import decide

    decision = decide(results)
    save(work / "decision.json", decision)
    files = {k: work / k for k in ("decision.json", "plan.json", "plan-receipt.json")}
    files["release.json"] = ROOT / "release.json"
    for seed in CFG["seeds"]:
        run = work / f"seed-{seed}"
        files[f"{seed}/receipt.json"] = (
            work / "download" / f"consensus-{seed}.tar.gz.json"
        )
        files[f"{seed}/complete.json"] = run / "complete.json"
        for f in (run / "reports").iterdir():
            if not f.name.startswith("."):
                files[f"{seed}/" + f.name] = f
    out = work / "download" / "consensus-review.tar.gz"
    receipt = pack(out, files)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        unpack(out, receipt, Path(tmp))
    receipt["contains_weights"] = False
    save(Path(str(out) + ".json"), receipt)
    print("Development complete", decision, flush=True)
    print("Review", out, receipt["sha256"], flush=True)
