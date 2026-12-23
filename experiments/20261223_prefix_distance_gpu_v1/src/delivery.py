"""Build complete archives and verify them out of the source checkout."""

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import torch

from .identity import ROOT, atomic, check, read, save, stamp
from .inference import encode
from .inference import read as decode
from .train import advance, resume


def torch_save(path, x):
    with atomic(path) as temp:
        with temp.open("wb") as f:
            torch.save(x, f)


def pack(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {k: stamp(p) for k, p in files.items()}
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        m = Path(folder) / "manifest.json"
        save(m, manifest)
        with atomic(path) as tmp:
            with tarfile.open(tmp, "w:gz", compresslevel=2) as f:
                for k, p in {**files, "manifest.json": m}.items():
                    if (
                        not p.is_file()
                        or p.is_symlink()
                        or Path(k).is_absolute()
                        or ".." in Path(k).parts
                    ):
                        raise ValueError(k)
                    f.add(p, arcname=k, recursive=False)
    save(Path(str(path) + ".json"), dict(name=path.name, **stamp(path)))


def unpack(path, root):
    check(path, read(Path(str(path) + ".json")))
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            dest = root / member.name
            if not member.isfile() or root.resolve() not in dest.resolve().parents:
                raise ValueError(member.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                shutil.copyfileobj(archive.extractfile(member), f)
    for k, r in read(root / "manifest.json").items():
        check(root / k, r)


@torch.no_grad()
def witness(net, x, unit):
    result = {}
    for n in sorted({1, max(1, net.n // 2), net.n}):
        z = encode(net, x[:2, :n], unit)
        y, k = decode(net, z, unit)
        result[str(n)] = (z.cpu(), y.cpu(), k.cpu())
    return result


def tensors(opt):
    # CPU serialization also covers moments. Keep steps explicit.
    return [{k: v.detach().cpu() for k, v in s.items()} for s in opt.state.values()]


def audit_recovery(folder, plan, example, pilot, device):
    r = read(folder / "latest.json")
    net, opt, step, _ = resume(folder, plan, r["seed"], device, plan["architecture"])
    x = example.to(device)
    obj = {"before": witness(net, x, plan["unit"]), "step": step, "pilot": pilot}
    if not opt.state or not all(int(v["step"]) == step for v in opt.state.values()):
        raise ValueError("Adam step")
    if pilot:
        advance(
            net,
            opt,
            x,
            plan["unit"],
            plan["chunk"],
            plan["beta"],
            step + 1,
            plan["steps"],
            arm=plan["arm"],
        )
        obj["next"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        obj["next_adam"] = tensors(opt)
    return obj


def compare(expected, actual):
    if expected["step"] != actual["step"] or expected["pilot"] != actual["pilot"]:
        raise ValueError("Stage mismatch")
    for k, (z, y, n) in expected["before"].items():
        zz, yy, nn = actual["before"][k]
        torch.testing.assert_close(nn, n, rtol=0, atol=0)
        torch.testing.assert_close(zz, z, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(yy, y, rtol=1e-7, atol=1e-7, equal_nan=True)
    if actual["pilot"]:
        torch.testing.assert_close(
            actual["next"], expected["next"], rtol=1e-5, atol=1e-7
        )
        torch.testing.assert_close(
            actual["next_adam"], expected["next_adam"], rtol=1e-5, atol=1e-7
        )


def sources():
    return {
        k: ROOT / k for k in [*read(ROOT / "release.json")["files"], "release.json"]
    }


def deliver(folder, dest, plan, example, pilot, device, extras):
    r = read(folder / "latest.json")
    if r["step"] != plan["steps"] and not pilot:
        raise RuntimeError("incomplete")
    expected = audit_recovery(folder, plan, example, pilot, device)
    save(folder / "plan.json", plan)
    save(
        folder / "publication.json",
        dict(release=plan["source"]["release"], commit=plan["source"]["commit"]),
    )
    torch_save(folder / "fixture.pt", dict(x=example.cpu(), expected=expected))
    files = sources()
    files.update(
        {
            k: folder / k
            for k in (
                "latest.json",
                r["name"],
                "fixture.pt",
                "plan.json",
                "publication.json",
            )
        }
    )
    files.update(extras)
    dest.parent.mkdir(exist_ok=True, parents=True)
    pack(dest, files)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        unpack(dest, Path(tmp))
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        subprocess.run(
            [sys.executable, "-B", "-m", "src.replay"],
            cwd=tmp,
            env=env,
            check=True,
        )
    reports = {
        k: stamp(folder / k)
        for k in (
            "latest.json",
            "results.json",
            "history.json",
            "learning.json",
            *(p.name for p in sorted(folder.glob("calibration-*.npz"))),
            "examples.npz",
            "trace.npz",
            "all-prefixes.npz",
            "isolated.npz",
        )
        if (folder / k).exists()
    }
    ok = dict(
        reports=reports,
        archive=dest.name,
        step=r["step"],
        clean=True,
        pilot=pilot,
        **stamp(dest),
    )
    save(folder / "export-receipt.json", ok)
    print("Archived and replayed", ok, flush=True)
    return ok


def interrupted(work, action, error):
    dest = work / "download" / f"interrupted-{time.time_ns()}"
    dest.mkdir(parents=True, exist_ok=False)
    save(
        dest / "status.json",
        dict(
            action=action, complete=False, message=str(error), kind=type(error).__name__
        ),
    )
    for p in (work / "plan.json", work / "plan-receipt.json", work / "addresses.json"):
        if p.is_file():
            shutil.copyfile(p, dest / p.name)
    for p in work.glob("*-seed-*/latest.json"):
        r = read(p)
        src = p.parent / r["name"]
        if r["name"] != f"step-{r['step']}.pt":
            raise ValueError("bad name")
        check(src, r)
        d = dest / p.parent.name
        d.mkdir()
        shutil.copyfile(p, d / p.name)
        os.link(src, d / src.name)
    print("Partial only. Preserve work and log:", dest, flush=True)
