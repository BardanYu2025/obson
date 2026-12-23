"""Atomic protocol-bound resume and standalone price-state replays."""

import subprocess
import sys
import tarfile
import numpy as np
import torch
from .identity import ROOT, CFG, stamp, check, read, save, atomic, sha
from .train import fingerprint, update
from .net import independent
from .public import reader
from .inference import encode


def restore(net, opt, ck, seed, key):
    if ck["seed"] != seed or ck["key"] != key or not 0 <= ck["step"] <= CFG["steps"]:
        raise ValueError("checkpoint identity")
    if fingerprint(net.fixed) != ck["fixed"]:
        raise ValueError("wrong initial map")
    net.load_state_dict(ck["net"], strict=True)
    if fingerprint(net.fixed) != ck["fixed"]:
        raise ValueError("changed immutable control")
    for k, o in opt.items():
        o.load_state_dict(ck["opt"][k])
    return ck["step"]


def snapshot(net, opt, seed, key, step, history):
    return dict(
        net=net.state_dict(),
        opt={k: o.state_dict() for k, o in opt.items()},
        seed=seed,
        step=step,
        key=key,
        history=history,
        fixed=fingerprint(net.fixed),
    )


def write(path, obj):
    with atomic(path) as t, t.open("wb") as f:
        torch.save(obj, f)
    return stamp(path)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def resume(folder, net, opt, seed, key):
    latest = folder / "latest.json"
    if not latest.exists():
        return 0, []
    rec = read(latest)
    f = folder / f"step-{rec['step']}.pt"
    check(f, rec["stamp"])
    obj = load(f)
    step = restore(net, opt, obj, seed, key)
    if step != rec["step"] or step != len(obj["history"]):
        raise ValueError("cursor mismatch")
    return step, obj["history"]


def checkpoint(folder, net, opt, seed, key, step, history):
    f = folder / f"step-{step}.pt"
    mark = write(f, snapshot(net, opt, seed, key, step, history))
    check(f, mark)
    save(folder / "latest.json", dict(step=step, stamp=mark))
    old = sorted(
        (
            p
            for p in folder.glob("step-*.pt")
            if p.stem[5:].isdigit() and int(p.stem[5:]) < step
        ),
        key=lambda p: int(p.stem[5:]),
    )
    for p in old[:-1]:
        p.unlink()
    return f


@torch.no_grad()
def witness(net, q, device):
    lengths = torch.full((len(q),), q.shape[1], device=device, dtype=torch.long)
    z, _, _, _ = encode(net, torch.tensor(q, device=device), lengths)
    bp, _, p = independent(net, z)
    return dict(record=z.cpu().contiguous(), bp=bp.cpu(), price=p.cpu())


def replay_file(net, ck, device):
    # Decode a saved record before encoding anything or reading raw examples.
    with torch.no_grad():
        z = ck["witness"]["record"].to(device)
        bp, _, p = independent(reader(net, device), z)
        torch.testing.assert_close(bp.cpu(), ck["witness"]["bp"], rtol=0, atol=0)
        torch.testing.assert_close(p.cpu(), ck["witness"]["price"], rtol=0, atol=0)
        rebuilt = witness(net, ck["q"].numpy(), device)
        torch.testing.assert_close(rebuilt["record"], z.cpu(), rtol=0, atol=0)


def fresh(checkpoint, proof):
    if torch.cuda.is_initialized():
        # The verification process has its own allocator.
        torch.cuda.empty_cache()
    subprocess.run(
        [sys.executable, "-B", "-m", "src.replay", str(checkpoint), str(proof)],
        cwd=ROOT,
        check=True,
    )


def proof(net, opt, file, data, device, seed, budget=None, rows=None):
    q, _ = data.arrays(data.full["train", 1][:4])
    obj = dict(
        q=torch.tensor(q),
        witness=witness(net, q, device),
        file=stamp(file),
        seed=seed,
        weights=fingerprint(net),
        adam=fingerprint({k: o.state_dict() for k, o in opt.items()}),
    )
    if rows is not None:
        from types import SimpleNamespace

        rows = rows.copy()
        tape = np.concatenate([data.tape[u : u + n] for u, n, k in rows])
        rows[:, 0] = np.r_[0, rows[:, 1].cumsum()[:-1]]
        batch = SimpleNamespace(tape=tape, scale=data.scale)
        obj.update(
            rows=torch.tensor(rows),
            tape=torch.tensor(tape),
            scale=torch.tensor(data.scale),
            budget=budget,
        )
        step = load(file)["step"] + 1
        update(net, opt, batch, rows, budget, step)
        obj["after"] = fingerprint(net)
        obj["adam_after"] = fingerprint({k: o.state_dict() for k, o in opt.items()})
    out = file.parent / "proof.pt"
    write(out, obj)
    fresh(file, out)


def package(out, members):
    if len(members) != len(set(members)) or any(
        p.is_symlink() or not p.is_file() for p in members.values()
    ):
        raise ValueError("invalid export")
    with atomic(out) as tmp:
        with tarfile.open(tmp, "w:gz", compresslevel=2) as arc:
            for k, p in sorted(members.items()):
                arc.add(p, arcname=k, recursive=False)
        import hashlib

        with tarfile.open(tmp, "r|gz") as arc:
            seen = set()
            for item in arc:
                assert item.isfile() and item.name in members and item.name not in seen
                assert hashlib.file_digest(
                    arc.extractfile(item), "sha256"
                ).hexdigest() == sha(members[item.name])
                seen.add(item.name)
            assert seen == set(members)
    receipt = dict(name=out.name, **stamp(out), members=len(members))
    save(out.with_name(out.name + ".json"), receipt)
    return receipt


def export(work, folder, seed):
    members = {}
    for name in ["plan.json", "plan-receipt.json"]:
        members[name] = work / name
    for name in [
        "latest.json",
        "proof.pt",
        "public.pt",
        f"step-{CFG['steps']}.pt",
        "learning.json",
        "history.json",
    ]:
        members[name] = folder / name
    for name in [*read(ROOT / "release.json")["files"], "release.json"]:
        members["code/" + name] = ROOT / name
    for name in ("publication.json", "delivery-ticks.json"):
        if (ROOT / name).is_file():
            members["code/" + name] = ROOT / name
    for p in folder.glob("sample-*.npz"):
        members[p.name] = p
    for p in (folder / "scores").iterdir():
        if not p.name.startswith("."):
            members["scores/" + p.name] = p
    return package(work / "download" / f"geometry-{seed}.tar.gz", members)
