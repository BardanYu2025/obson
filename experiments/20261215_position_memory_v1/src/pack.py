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
from .identity import atomic, check, sha, read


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
    return dict(name=path.name, bytes=path.stat().st_size, sha256=sha(path), members=members)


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


@torch.no_grad()
def witness(pair, x):
    rows = []
    for i, m in enumerate(pair.models):
        z = m.encode(x.to(pair.device), bool(i))
        rows.extend([z.cpu(), *(y.cpu() for y in m.query(z, 403, 512, 7, 13))])
    return rows


def verify_restore(root, device):
    from .identity import release
    from .train import Pair

    for k, stamp in read(root / "members.json").items():
        check(root / k, stamp)
    plan = read(root / "plan.json")
    if release() != plan["source"]["release"]:
        raise ValueError("Release mismatch")
    check(root / "plan.json", read(root / "plan-receipt.json"))
    example = torch.load(root / "example.pt", map_location="cpu", weights_only=True)
    pair = Pair(example["seed"], device)
    pair.restore(root, sha(root / "plan.json"))
    if pair.step != example["step"]:
        raise ValueError("Wrong checkpoint")
    for a, b in zip(witness(pair, example["x"]), example["outputs"], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    print(
        "Isolated restore OK", pair.seed, pair.step, "both states, answers and optimizers", flush=True
    )


def publish(work, pair, x):
    from .identity import ROOT, save

    folder = work / f"seed-{pair.seed}"
    dest = work / "download" / f"position-pair-{pair.seed}.tar.gz"
    from .identity import release

    if release() != read(work / "plan.json")["source"]["release"]:
        raise ValueError("Source changed before export")
    write_state(
        folder / "example.pt", dict(x=x, outputs=witness(pair, x), seed=pair.seed, step=pair.step)
    )
    files = {
        "experiment/" + k: ROOT / k for k in [*read(ROOT / "release.json")["files"], "release.json"]
    }
    files.update(
        {
            p.name: p
            for p in (
                work / "plan.json",
                work / "plan-receipt.json",
                folder / "example.pt",
                folder / "latest.json",
                folder / f"step-{pair.step}.pt",
            )
        }
    )
    receipt = pack(dest, files)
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
    save(dest.with_suffix(".gz.json"), receipt)
    return receipt


def export_review(work, receipts):
    from .identity import save, CFG

    folder = work / "review"
    dest = work / "download" / "position-review.tar.gz"
    save(folder / "archives.json", receipts)
    files = {
        f.name: f
        for f in folder.iterdir()
        if not f.name.startswith(".") and f.suffix in (".json", ".npz")
    }
    files.update({k: work / k for k in ("plan.json", "plan-receipt.json")})
    for seed in CFG["seeds"]:
        rel = f"seed-{seed}/latest.json"
        files[rel] = work / rel
    receipt = pack(dest, files)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        unpack(dest, receipt, Path(tmp))
    save(dest.with_suffix(".gz.json"), receipt)
    save(work / "complete.json", dict(review=receipt, archives=receipts, plan=sha(work / "plan.json")))
    print("Verified development package", dest, receipt["sha256"], flush=True)


def preserve(work, mode, exc):
    """Reference the last complete pair even if space is too low to make a copy."""
    from .identity import save, CFG
    import time

    name = work / "download" / f"interrupted-{time.time_ns()}"
    files = {}
    for seed in CFG["seeds"]:
        folder = work / f"seed-{seed}"
        note = folder / "latest.json"
        if not note.exists():
            continue
        meta = read(note)
        path = folder / f"step-{int(meta['step'])}.pt"
        check(path, meta)
        files[f"seed-{seed}"] = meta
        name.mkdir(parents=True, exist_ok=True)
        os.link(path, name / f"seed-{seed}-{path.name}")
    save(name / "interrupted.json", dict(mode=mode, error=str(exc), checkpoints=files))
    print("Interruption record", name, flush=True)
