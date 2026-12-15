"""Only synthetic candles. CUDA enforcement stays in the shipping entrypoint."""

import json
import subprocess
import sys
import time
import numpy as np
import torch
import pytest
from src import data, pack, identity, cli, evaluate, reference
from src.identity import CFG, read, save, sha
from test_pair import synthetic, DEV


def test_decisions():
    def good():
        return dict(retrieval=0.82, mae=2.46, same=0.81, flip=0.81, amplitude_p90=5.0)

    r = {f"{arm}-{s}": good() for arm in CFG["arms"] for s in CFG["seeds"]}
    h = {k: good() for k in r}

    def delta(*_):
        return dict(order=[0.001, 0.1], mae=[0.01, 0.5])

    assert evaluate.judge(r, h, delta)["decision"] == "retain-control"
    for seed in CFG["seeds"]:
        r[f"position-{seed}"]["retrieval"] = 0.86
    assert evaluate.judge(r, h, delta)["decision"] == "position"
    h["position-43"]["amplitude_p90"] = 9
    assert evaluate.judge(r, h, delta)["decision"] == "retain-control"
    for seed in CFG["seeds"]:
        r[f"control-{seed}"]["retrieval"] = 0.80
    assert evaluate.judge(r, h, delta)["decision"] == "insufficient"
    r["position-42"]["same"] = 0.70
    assert evaluate.judge(r, h, delta)["decision"] == "stop-recipe"


def test_paired_ci():
    query = [("x", i % 4, i, 0, 1) for i in range(8)]
    pairs = np.array([[i, 0, 1, 1, 1] for i in range(8)])
    bank = np.array([[1, 1, 0, 0], [-1, -1, 0, 0]])
    qs = np.tile(bank[0], (8, 1))
    older = np.ones_like(qs)
    older[:, 0] = -1
    b = dict(a=bank, b=bank, raw=bank)
    q = dict(a=qs, b=older, raw=qs)
    fn = evaluate.bootstrap(query, q, b, pairs)
    assert fn("a", "b", "b") == dict(order=[0.5, 0.5], mae=[1.0, 1.0], references=["b", "b"])
    assert fn("a", "a", "a")["order"] == [0.0, 0.0]


def test_export_replay(tmp_path, monkeypatch):
    # Seal an isolated test fixture. The experiment source directory remains untouched.
    src = identity.ROOT
    fake = tmp_path / "fixture"
    fake.mkdir()
    import shutil

    for name in ("src", "configs"):
        shutil.copytree(src / name, fake / name)
    monkeypatch.setattr(identity, "ROOT", fake)
    monkeypatch.setitem(CFG, "steps", 36)
    monkeypatch.setitem(CFG, "checkpoint", 18)
    save(fake / "configs/protocol.json", CFG)
    files = {f.relative_to(fake).as_posix(): sha(f) for f in fake.rglob("*") if f.is_file()}
    save(fake / "release.json", dict(id=src.name, schema="babel.experiment.release.v1", files=files))
    work = tmp_path / "mock"
    work.mkdir()
    bars, runs = synthetic()
    items, prefix, stats = data.schedule(runs, bars, False)
    source = dict(release=identity.release(), exposure=stats)
    saved = subprocess.run

    def cpu_verify(cmd, **kwargs):
        assert cmd[-2] == "restore"
        entry = "from src.pack import verify_restore; from pathlib import Path; import torch; torch.set_num_threads(1); verify_restore(Path.cwd().parent,torch.device('cpu'))"
        return saved([sys.executable, "-B", "-c", entry], **kwargs)

    monkeypatch.setattr(pack.subprocess, "run", cpu_verify)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: None)
    panels = {1: ([0], [1], {})}
    cli.preflight(work, source, DEV, bars, items, prefix, panels, 0.0, time.monotonic() + 7000)
    with pytest.raises(ValueError):
        cli.plan_at(work, dict(source, release="wrong"))

    # Build a synthetic multi-block bank for the full score/export path.
    def rows(first, n, offset):
        return [
            (str(i % 24), i % 27, (i % 72) * 540, first + i, first + i)
            for i in range(offset, offset + n)
        ]

    bank = rows(0, 72, 0)
    queries = rows(500, 2160, 0)
    groups = {}
    for band, arr in zip(evaluate.BANDS, reference.batches(bank + queries, bars), strict=True):
        b = {k: v[: len(bank)] for k, v in arr.items()}
        q = {k: v[len(bank) :] for k, v in arr.items()}
        ix = reference.pairs(bank, queries, b["raw"], q["raw"])
        score = reference.score(bank, queries, b, q)
        assert score["supported"]
        groups[band] = b, q, ix, score
    panels = {1: (bank, queries, groups)}
    cli.train(work, source, DEV, bars, items, prefix, panels, time.monotonic() + 600)
    done = read(work / "complete.json")
    assert len(done["archives"]) == 2
    result = tmp_path / "result"
    pack.unpack(work / "download" / "position-review.tar.gz", done["review"], result)
    assert read(result / "metrics.json")["1"]["recent"]["windows"] == 2160
    for seed in CFG["seeds"]:
        assert len(read(result / f"history-{seed}.json")["updates"]) == 36
    assert json.loads((result / "decision.json").read_text())["scope"].startswith("one-minute")


def test_single_job_and_preflight_required(monkeypatch, tmp_path):
    import fcntl
    from src import supervise

    work = tmp_path / "babel-position-memory-v1"
    work.mkdir()
    monkeypatch.setenv("BABEL_WORK", str(work))
    monkeypatch.setattr(supervise, "release", lambda: "sealed")
    monkeypatch.setattr(supervise, "revision", lambda: "committed")
    monkeypatch.setattr(sys, "argv", ["fixture", "run"])
    with (work / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit, match="Already running"):
            supervise.main()
    with pytest.raises(SystemExit, match="Preflight required"):
        supervise.main()
    save(work / "budget.json", dict(charged=7195, release="sealed"))
    monkeypatch.setattr(sys, "argv", ["fixture", "preflight"])
    with pytest.raises(SystemExit, match="No active budget"):
        supervise.main()


def test_fixed_projection_and_gate():
    bars, _ = synthetic()
    from src.train import Pair

    ctrl = Pair(42, DEV)
    grid = cli.model_grid([ctrl], DEV)
    assert grid["position-42"][0] is grid["position-42_no_child"][0]
    first = evaluate.predict(bars, [0, 540, 1080], grid, DEV)
    for chunk in first:
        for item in chunk.values():
            np.testing.assert_array_equal(item, chunk["zero"])
    with torch.no_grad():
        ctrl.models[1].boundary[-1].bias.fill_(1)
        ctrl.models[1].amplitude[-1].weight.normal_()
    new = evaluate.predict(bars, [0, 540, 1080], grid, DEV)
    for a in new:
        np.testing.assert_array_equal(a["control-42"], a["zero"])
        assert not np.array_equal(a["position-42"], a["position-42_no_child"])
        assert not np.array_equal(a["position-42"], a["position-42_projection"])
