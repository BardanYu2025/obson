"""Rehearse both seeds and interruption using generated bars and invented weights."""

import copy
import shutil

import numpy as np
import pytest
import torch
from src import cli, export
from src.data import as_inputs, digest
from src.diagnose import keys, paths, replay
from src.identity import CFG, ROOT, SOURCE, read, save, sha
from src.net import Memory
from src.parents import checked_archive, fingerprint, restore
from test_diagnosis import fixture


def create_fake(folder, seed, quotes):
    tmp = folder / str(seed)
    tmp.mkdir(parents=True)
    nets = []
    output = []
    obs, local, _ = map(torch.from_numpy, as_inputs(quotes))
    for j, arm in enumerate(CFG["arms"]):
        torch.manual_seed(seed)
        initial = fingerprint(Memory(arm))
        torch.manual_seed(92913 + seed + j)
        m = Memory(arm).eval().requires_grad_(False)
        h, u, _, _, p = m(local, obs)
        output.extend([h.half(), u.half(), p])
        nets.append(m)
    plan = dict(
        protocol=dict(arms=CFG["arms"]),
        source=dict(commit="synthetic", release="dummy"),
        preflight={str(k): {"initial": init_hash(k)} for k in CFG["seeds"]},
    )
    save(tmp / "plan.json", plan)
    table = np.zeros((4096, 96), dtype="i8")
    np.save(tmp / "schedule.npy", table)
    meta = dict(initial=initial, seed=seed, step=4096, plan=sha(tmp / "plan.json"))
    with (tmp / "step-4096.pt").open("wb") as f:
        torch.save(
            dict(**meta, arms=CFG["arms"], states=[m.state_dict() for m in nets]), f
        )
    with (tmp / "example.pt").open("wb") as f:
        torch.save(
            dict(seed=seed, step=4096, quotes=torch.tensor(quotes), output=output), f
        )
    note = dict(
        **meta,
        exposure=digest(table),
        file="step-4096.pt",
        sha256=sha(tmp / "step-4096.pt"),
        final=[fingerprint(m) for m in nets],
    )
    save(tmp / "latest.json", note)
    spec = export.archive(
        folder / f"fake-{seed}.tar.gz", {f.name: f for f in tmp.iterdir()}
    )
    return dict(**spec, latest=note)


def init_hash(seed):
    torch.manual_seed(seed)
    return fingerprint(Memory("first"))


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    bars, panels = fixture()
    folder = tmp_path / "inputs"
    specs = {
        str(s): create_fake(folder, s, bars["x"][:513, :4][None].copy())
        for s in (42, 43)
    }
    control = copy.deepcopy(SOURCE["panel"])
    for part in ("calibration", "development"):
        for key, q in panels[part].items():
            control[part][key]["addresses"] = digest(q["ix"])
    for k, v in dict(
        panel=control,
        source_release="dummy",
        source_commit="synthetic",
        archives=specs,
        plan=specs["42"]["latest"]["plan"],
    ).items():
        monkeypatch.setitem(SOURCE, k, v)
    return folder, bars, panels


def test_mismatches(synthetic, monkeypatch):
    folder, _, _ = synthetic
    restore(folder, 42, torch.device("cpu"))
    meta = SOURCE["archives"]["42"]
    monkeypatch.setitem(meta["latest"], "seed", 43)
    with pytest.raises(ValueError, match="Wrong seed"):
        checked_archive(folder, 42)
    with (folder / meta["name"]).open("r+b") as f:
        f.write(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_archive(folder, 42)


def test_end_to_end(synthetic, tmp_path, monkeypatch):
    folder, bars, panels = synthetic
    work = tmp_path / "work"
    work.mkdir()
    # Stand-in sealed source for the isolated export subprocess. Never replace real files.
    root = tmp_path / "simulation"
    shutil.copytree(
        ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    save(root / "configs/binding.json", SOURCE)
    save(root / "configs/protocol.json", CFG)
    save(
        root / "release.json",
        dict(
            id=ROOT.name,
            schema="babel.experiment.release.v1",
            files={
                p.relative_to(root).as_posix(): sha(p)
                for p in root.rglob("*")
                if p.is_file()
            },
        ),
    )
    monkeypatch.setattr(export, "ROOT", root)
    stamp = {"release": sha(root / "release.json"), "commit": "fake"}
    monkeypatch.setattr(cli, "published", lambda: stamp)
    monkeypatch.setattr(
        cli, "device_setup", lambda: (torch.device("cpu"), {"gpu": "synthetic"})
    )
    monkeypatch.setattr(cli, "market", lambda *_: (folder, bars, panels))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_: 0)
    with pytest.raises(ValueError, match="Preflight required"):
        cli.run(work, folder, "run", stamp)
    cli.run(work, folder, "preflight", stamp)
    assert not (work / "records").exists()
    from src import diagnose

    original = diagnose.store

    def stop(*args):
        original(*args)
        raise InterruptedError("simulated")

    monkeypatch.setattr(diagnose, "store", stop)
    with pytest.raises(InterruptedError):
        cli.run(work, folder, "run", stamp)
    _, first, _ = paths(work, keys()[0])
    initial = first.stat().st_mtime_ns
    monkeypatch.setattr(diagnose, "store", original)
    cli.run(work, folder, "run", stamp)
    assert first.stat().st_mtime_ns == initial
    assert len(replay(work)["runs"]) == 16
    assert read(work / "decision.json")["updates"] == 0
    assert (work / "download/order-full.tar.gz").is_file()
    cli.run(work, folder, "run", stamp)
    with first.open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="SHA mismatch"):
        replay(work)
