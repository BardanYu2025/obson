"""Run a tiny CPU-only synthetic fixture through the real save/export/restore logic."""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from src import cli, delivery, train
from src.delivery import deliver, interrupted, unpack
from src.identity import CFG, ROOT, check, read, save, sha, stamp
from src.train import advance, persist, resume, start


@pytest.fixture
def fake(monkeypatch):
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=runs) as tmp:
        w = Path(tmp)
        new = w / "fixture"
        for name in ("src", "configs"):
            shutil.copytree(
                ROOT / name, new / name, ignore=shutil.ignore_patterns("__pycache__")
            )
        files = {
            p.relative_to(new).as_posix(): sha(p) for p in new.rglob("*") if p.is_file()
        }
        save(
            new / "release.json",
            dict(id=ROOT.name, schema="babel.experiment.release.v1", files=files),
        )
        src = dict(release=sha(new / "release.json"), commit="e" * 40)
        monkeypatch.setattr(delivery, "ROOT", new)
        for k, v in dict(
            n=8,
            width=12,
            dimension=48,
            lengths=[4, 8],
            checkpoint_every=32,
            seeds=[381],
            windows=33,
            epochs=4,
            old_step=9,
        ).items():
            monkeypatch.setitem(CFG, k, v)
        plan = dict(
            unit=3.0,
            architecture=train.architecture(),
            synthetic=True,
            steps=33,
            initial={"381": cli.fingerprint(start(381, torch.device("cpu"))[0])},
            chunk=4,
            beta=0.2,
            source=src,
            typical=[0.3, 0.1],
            stats={
                "support": dict.fromkeys(
                    ["full", "tick"], dict(products=2, effective=2.0)
                )
            },
        )
        save(w / "plan.json", plan)
        save(w / "plan-receipt.json", stamp(w / "plan.json"))
        q = np.random.default_rng(24).normal(1000, 1, (8, 8))
        q = np.stack([q, q + 0.1, q - 0.1, q], axis=2)
        yield w, plan, q, torch.device("cpu")


def test_restore_next_and_independent_archive(fake):
    w, plan, q, device = fake
    plan = dict(plan, arm="original")
    p = torch.tensor(q[:4])
    m, opt = start(381, device)
    advance(m, opt, p, 3.0, 4, 0.2, 1, 33)
    persist(w, m, opt, 1, plan, 381, [])
    advance(m, opt, p, 3.0, 4, 0.2, 2, 33)
    a, b, step, _ = resume(w, plan, 381, device)
    advance(a, b, p, 3.0, 4, 0.2, step + 1, 33)
    for x, y in [(m, a), (opt, b)]:
        torch.testing.assert_close(x.state_dict(), y.state_dict(), atol=0, rtol=0)
    with pytest.raises(ValueError):
        resume(w, dict(plan, beta=0.5), 381, device)
    dest = w / "out/pilot.tar.gz"
    deliver(w, dest, plan, p, True, device, {})
    with dest.open("ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError):
        unpack(dest, w / "broken")


def test_resume_monitor_and_delivery(fake, monkeypatch):
    w, plan, q, device = fake
    rows = [["rb", str(i), i, i // 2] for i in range(8)]
    save(w / "addresses.json", rows)
    monkeypatch.setattr(cli, "quotes", lambda b, r, d: (q, np.ones(8) * 0.1))
    monkeypatch.setattr(cli, "batch", lambda b, r, o, s, d: torch.tensor(q[:4]))

    def fire(*args, **kwargs):
        persist(*args, **kwargs)
        if args[3] == 9:
            raise KeyboardInterrupt("interrupt after milestone")

    args = (
        w,
        {},
        None,
        rows,
        rows,
        rows,
        {381: (np.arange(132) % 8).reshape(33, 4)},
        {},
        device,
    )
    monkeypatch.setattr(cli, "persist", fire)
    with pytest.raises(KeyboardInterrupt) as exc:
        cli.run(*args)
    interrupted(w, "run", exc.value)
    folder = w / "original-seed-381"
    assert read(folder / "latest.json")["step"] == 9
    monkeypatch.setattr(cli, "persist", persist)
    cli.run(*args)
    cli.run(*args)
    assert [x["step"] for x in read(folder / "history.json") if "monitor" in x] == [
        0,
        *cli.milestones(33),
    ]
    report = read(folder / "results.json")
    assert report["decision"]["promotion"] is False
    assert report["prefix_census"]["bar_questions"] == 288
    assert all(
        "fit" in item for item in read(folder / "history.json") if "monitor" in item
    )
    assert len(report["scores"]) == 3 and len(report["interventions"]) == 6
    assert report["same_history"]["windows"] == [0, 2, 4, 6]
    with np.load(folder / "trace.npz") as f:
        assert f["values"].shape == (4, 4, 8, 10)
    doc = read(w / "complete.json")
    assert doc["receipts"]["original-seed-381"]["clean"]
    check(w / "download/distance-review.tar.gz", doc["review"])
    check(
        w / "download/distance-original-seed-381.tar.gz",
        doc["receipts"]["original-seed-381"],
    )
    assert len(read(folder / "learning.json")["curve"]) == 1 + len(cli.milestones(33))
    with np.load(folder / "calibration-9.npz") as f:
        assert np.array_equal(f["truth"], q[:4])
    assert len(list(folder.glob("snapshot-*.pt"))) == len(cli.milestones(33)) - 1
    assert doc["receipts"]["distance-seed-381"]["clean"]
    assert read(w / "decision.json")["outcome"] == "insufficient_support"
    with pytest.raises(ValueError):
        resume(folder, dict(plan, arm="distance"), 381, device)


def test_both_pilot_paths(fake, monkeypatch):
    w, plan, q, device = fake
    monkeypatch.setattr(cli, "N", 8)
    monkeypatch.setattr(cli, "batch", lambda b, r, o, s, d: torch.tensor(q[:4]))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda dev: 0)
    pilots = []
    for arm in CFG["arms"]:
        root = w / "smoke" / arm
        pilot = cli.pilot(root, dict(plan, arm=arm), None, None, None, 381, device)
        assert pilot["arm"] == arm and len(pilot["timings"]) == 4
        pilots.append(pilot)
    assert pilots[0]["initial"] == pilots[1]["initial"]
    assert pilots[0]["audit"]["encoder"][1] == pilots[1]["audit"]["encoder"][1]
    assert pilots[0]["audit"]["encoder"][0] != pilots[1]["audit"]["encoder"][0]
