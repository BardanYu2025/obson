"""Atomic matrix checkpoints, self-contained export and fresh-process replay."""

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
import numpy as np
import torch
from .identity import CFG, ROOT, read, save, sha, check, atomic
from .data import gather, prices, drop
from .inference import check as reference
from .transport import encode, decode
from .matrix import Matrix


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


def checkpoint(folder, trial, token, curve):
    name = f"step-{trial.step}.pt"
    tensor_file(folder / name, dict(token=token, trial=trial.state(), curve=curve))
    save(
        folder / "latest.json",
        dict(file=name, step=trial.step, token=token, **stamp(folder / name)),
    )


def restore(folder, seed, device, token, weights=None):
    trial = Matrix(seed, device, weights)
    if not (folder / "latest.json").exists():
        if list(folder.glob("step-*.pt")):
            raise ValueError("orphan checkpoint, preserve evidence")
        return trial, {}
    rec = read(folder / "latest.json")
    if rec["token"] != token or rec["file"] != f"step-{rec['step']}.pt":
        raise ValueError("different run")
    f = folder / rec["file"]
    check(f, rec)
    obj = torch.load(f, map_location="cpu", weights_only=True)
    assert obj["token"] == token
    trial.restore(obj["trial"])
    assert trial.step == rec["step"]
    expected = {
        str(i)
        for i in range(CFG["monitor_every"], trial.step + 1, CFG["monitor_every"])
    }
    if expected or obj["curve"]:
        expected.add("0")
    assert set(obj["curve"]) == expected
    return trial, obj["curve"]


def batch_arrays(p, stream, step):
    a = stream[min(step, len(stream) - 1)].copy()
    ids = a[:, 0].copy()
    a[:, 0] = np.arange(len(ids))
    return dict(
        q=torch.tensor(p.q[ids]),
        spec=torch.tensor(a),
        anchor=torch.tensor(p.grid[ids, :, 0, 0]),
    )


@torch.no_grad()
def witness(trial, inputs):
    device = trial.device
    raw = inputs["q"][:2].to(device)
    old = gather(
        raw,
        torch.arange(2, device=device),
        torch.zeros(2, device=device, dtype=torch.long),
    )
    x = gather(
        raw,
        torch.arange(2, device=device),
        torch.ones(2, device=device, dtype=torch.long),
    )
    anchor = (
        inputs["anchor"][:2].reshape(-1).numpy()
        + old.cpu().numpy()[:, 0, 0].astype("i8")
        + old.cpu().numpy()[:, 1, 1].astype("i8")
    )
    out = dict(anchor=anchor, ohlc=prices(x.cpu().numpy(), anchor))
    for k, net in trial.nets.items():
        v = reference(net, x)
        before = net(old, True)
        base = net(drop(net.recover(before, True)), True)
        neutral = x.clone()
        neutral[:, -1] = 0
        assert torch.equal(base, net(neutral, True))
        z = net(x, True)
        assert torch.equal((z - base)[:, -1], x[:, -1])
        assert torch.allclose(
            net.aligned_difference(z, base),
            net.read(z) - net.read(base),
            rtol=0,
            atol=2e-6,
        )
        out[k] = v
        out[k + "_read"] = net.read(z).cpu().numpy()
        encoded = encode(v[0])
        assert np.array_equal(decode(encoded), v[0])
        out[k + "_example"] = np.frombuffer(encoded, dtype="u1")
        assert np.array_equal(
            prices(net.recover(z, True).cpu().numpy(), anchor), out["ohlc"]
        )
    return out


def extra_update(trial, inputs):
    # Pilot only. The model used for the formal matrix is never derived from this copy.
    sample = inputs["spec"].to(trial.device)[None].expand(trial.step + 1, -1, -1)
    trial.advance(inputs["q"].to(trial.device), sample)
    return trial.hashes()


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


def export(work, folder, dest, trial, train, stream, pilot=False, synthetic=False):
    inputs = batch_arrays(train, stream, trial.step)
    tensor_file(folder / "replay.pt", inputs)
    arrays(folder / "witness.npz", witness(trial, inputs))
    save(
        folder / "expected.json",
        dict(
            pilot=pilot,
            seed=trial.seed,
            hashes=trial.hashes(),
            next=extra_update(trial, inputs) if pilot else None,
        ),
    )
    entries = {
        "experiment/" + k: ROOT / k
        for k in [*read(ROOT / "release.json")["files"], "release.json"]
    }
    for file in ("plan.json", "plan-receipt.json", "addresses.npz"):
        entries[file] = work / file
    for file in [
        read(folder / "latest.json")["file"],
        "latest.json",
        "replay.pt",
        "witness.npz",
        "expected.json",
    ]:
        entries["state/" + file] = folder / file
    if not pilot:
        from .charts import FILES

        for file in ["metrics.json", "evidence.npz", "curves-stamp.json", *FILES]:
            entries["state/" + file] = folder / file
    save(folder / "manifest.json", {k: stamp(p) for k, p in entries.items()})
    entries["manifest.json"] = folder / "manifest.json"
    rec = bundle(dest, entries)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        target = Path(tmp).resolve()
        unpack(dest, target)
        args = [sys.executable, "-B", "-m", "src.replay", str(target)]
        if synthetic:
            args.append("synthetic")
        env = {
            k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")
        }
        subprocess.run(args, cwd=target / "experiment", env=env, check=True)
    save(folder / "replayed.json", rec)
    return rec
