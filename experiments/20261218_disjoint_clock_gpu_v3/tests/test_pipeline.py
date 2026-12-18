"""Synthetic CPU path for two seeds, interruption and clean-process restoration."""

import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from src import address, cli, delivery, identity
from src.data import DT, digest
from src.identity import CFG, read, save, sha
from src.panel import allocate, exposure
from src.questions import qualify
from src.scope import mandate, original, validate_completed
from src.train import Trial

CPU = torch.device("cpu")


def artificial():
    rng = np.random.default_rng(391)
    n = 72
    origin = np.arange(n) * 576
    bars = np.zeros(n * 576, dtype=DT)
    blocks = np.repeat(np.arange(12) + 12, 6)
    bars["m"] = (blocks[:, None] * 40320 + np.arange(576)).ravel()
    q = bars["x"][:, :4].reshape(n, 576, 4)
    c = 10000 + rng.integers(-4, 5, size=(n, 576)).cumsum(1)
    c[1::2] = 20000 - c[::2]
    c[:, 200] = c[:, 199] + np.tile([4, -4], n // 2)
    c[:, 201] = c[:, 199]
    c[24:26, 93:96] = c[24:26, 93:94]  # Include completely flat development centers.
    c[37:48:2] = c[36:48:2]  # More local-order dates without adding opposed dates.
    o = np.column_stack([c[:, 0], c[:, :-1]])
    q[:, :, 0] = o
    q[:, :, 1] = np.maximum(c, o) + rng.integers(0, 5, c.shape)
    q[:, :, 2] = np.minimum(c, o) - rng.integers(0, 5, c.shape)
    q[:, :, 3] = c
    runs = [
        [
            "a",
            "EX.a01",
            1,
            "development" if i >= 24 else ("calibration" if i >= 16 else "train"),
            int(k),
            576,
        ]
        for i, k in enumerate(origin)
    ]
    rows = np.column_stack((origin, origin + 576, np.zeros(n, dtype="i8"), blocks))
    train = rows[:16:2].copy()
    train[:, 3] = np.arange(len(train)) + 1
    for j in range(16):
        bars["m"][j * 576 : (j + 1) * 576] = np.arange(576) + 40320 * (j // 2 + 1)
    p = dict(
        training=train,
        calibration=rows[16:24],
        single=rows[24:],
        turn=rows[24:],
        turnpairs=rows[24:],
        opposite=rows[24:48:2],
        fit=train,
        scale=np.array([1.0]),
        names=np.array(["a"]),
    )
    for seed in CFG["seeds"]:
        for label, a in zip(
            ("index", "role", "mask"),
            exposure(train, seed, CFG["steps"], CFG["batch"]),
            strict=True,
        ):
            p[label + str(seed)] = a
    for j in range(24, n):
        bars["m"][j * 576 : (j + 1) * 576] += (j % 6) // 2 * 1440
    return runs, bars, p


@pytest.fixture
def miniature(monkeypatch):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for k, v in dict(
        width=16,
        compact=8,
        heads=2,
        batch=4,
        steps=4,
        reference_step=2,
        retained_steps=[2],
        curve_lags=[2],
        forecast_panel=4,
        epochs=2,
        per_epoch=2,
        warmup=1,
        marks=[0, 2, 4],
        pilot_steps=2,
        save_every=2,
        audit_every=2,
        min_blocks=2,
        min_effective=3,
        min_products=1,
        min_pairs=1,
        min_pair_products=1,
        resamples=100,
        evaluation_batch=8,
        synthetic_cases=8,
        free_disk_gib=0,
    ).items():
        monkeypatch.setitem(CFG, k, v)
    runs, bars, p = artificial()
    return runs, bars, p


def test_two_seeds_four_arms(miniature, tmp_path, monkeypatch):
    runs, bars, p = miniature
    root = tmp_path / "source"
    for name in ("src", "configs", "scripts"):
        shutil.copytree(
            identity.ROOT / name,
            root / name,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    save(root / "configs/protocol.json", CFG)
    save(root / "configs/addresses.json", {k: digest(v) for k, v in p.items()})
    raw = original(qualify(runs, bars, p.copy()))
    assert [k for k, v in raw.items() if not v["eligible"]] == ["opposed"]
    save(root / "configs/original-coverage.json", raw)
    monkeypatch.setattr(address, "ROOT", root)
    monkeypatch.setattr(identity, "ROOT", root)
    monkeypatch.setattr(address, "design", lambda *_: p.copy())
    prefix = p.copy()
    qualify(runs, bars, prefix)
    allocate(prefix)
    prefix["offday"] = address.offday(prefix["opposite"], bars)
    save(
        root / "configs/prefix.json",
        {
            k: digest(v[:2] if k.startswith(("index", "role", "mask", "split")) else v)
            for k, v in prefix.items()
        },
    )
    panel, base = address.prepare_market(runs, bars)
    save(root / "configs/extra.json", base["new_support"])
    from src.challenge import support

    save(root / "configs/challenge.json", support(bars, panel))
    files = {str(f.relative_to(root)): sha(f) for f in root.rglob("*") if f.is_file()}
    save(
        root / "release.json",
        dict(id=CFG["experiment"], schema="babel.experiment.release.v1", files=files),
    )
    for mod in (identity, cli, delivery):
        monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(cli, "source", lambda _: dict(release=identity.release()))
    monkeypatch.setattr(cli, "market", lambda _: (runs, bars))

    monkeypatch.setattr(cli, "device_setup", lambda: CPU)
    execute = subprocess.run

    def child(cmd, **kw):
        assert cmd[2:5] == ["-m", "src.cli", "restore"]
        return execute(
            [
                sys.executable,
                "-B",
                "-c",
                """import torch,sys
from src import cli
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
cli.device_setup=lambda:torch.device("cpu")
sys.argv=["src.cli","restore",sys.argv[1]]
cli.main()""",
                cmd[-1],
            ],
            **kw,
        )

    monkeypatch.setattr(delivery.subprocess, "run", child)
    work = tmp_path / "experiment"
    work.mkdir()
    with pytest.raises(ValueError, match="preflight"):
        cli.execute(work, "run")
    cli.execute(work, "preflight")
    cli.execute(work, "preflight")
    assert not list(work.glob("seed-*"))
    plan = read(work / "plan.json")
    assert plan["mandate"] == mandate(plan["support"])
    assert plan["support"]["opposed"]["eligible"] is False
    token = sha(work / "plan.json")
    folder = work / "seed-42"
    t = Trial(42, CPU)
    cli.watch(t, panel, bars)
    for _ in range(2):
        t.next(bars, panel)
    cli.watch(t, panel, bars)
    delivery.checkpoint(t, folder, token)
    delivery.preserve(work, "run", RuntimeError("stopped"))
    assert len(list((work / "download").glob("interrupted-*/partial.tar.gz"))) == 1
    cli.execute(work, "run")
    receipt = read(work / "complete.json")
    validate_completed(receipt, plan)
    for rec in (receipt, read(work / "review/decision.json")):
        assert rec["scope"] == "mechanism_only"
        assert rec["promotion_allowed"] is False
        assert rec["original_eligible"] is False
        assert rec["conclusions"]["opposed"] == "unresolved_original_coverage"
        assert "passed" not in rec
    assert "checks" in read(work / "review/decision.json")
    for seed in CFG["seeds"]:
        result = read(work / f"review/score-{seed}.json")
        assert set(result["scores"]) == {"zero", "prior", "aligned", "disjoint", "stop"}
        for case in result["scores"].values():
            assert set(case["order"]) == {"local", "synchronous", "full"}
            assert case["replace"]["turn"]["false"]["score"] == 0
            assert case["direct"]["turn"]["false"]["n"] > 0
    assert set(receipt["archives"]) == {"42", "43"}
    files = receipt["review"]["members"]
    for name in (
        "trajectory.json",
        "curves.csv",
        "curves.html",
        "curve-42.json",
        "curve-43.json",
    ):
        assert name in files
    assert (work / "download/curves.html").read_text().count("<svg") == 70
    recorded = read(work / "review/decision.json")
    assert len(recorded["challenge"]["simultaneous"]) == 28
    assert len(recorded["simultaneous"]) == 82
    assert not recorded["promotion_allowed"]
    assert recorded["conclusions"]["attribution_supported"] == (
        recorded["challenge"]["supported"]
        and recorded["conclusions"]["all_exploratory_checks"]
    )
    assert set(read(work / "download/trajectory.json")["diagnosis"]) == {
        "local",
        "full",
    }
    for seed in CFG["seeds"]:
        snapshots = read(work / f"review/curve-{seed}.json")["points"]
        assert [r["step"] for r in snapshots] == CFG["marks"]
        assert all(set(r["arms"]) == set(CFG["arms"]) for r in snapshots)
        assert len(list((work / f"review/progress-{seed}").glob("*.receipt"))) == 4
        from src.curves import compact

        orig = read(work / f"review/score-{seed}.json")["scores"]
        for arm in CFG["arms"]:
            assert snapshots[-1]["arms"][arm]["development"] == compact(orig[arm])
            assert snapshots[0]["arms"][arm]["development"] == compact(orig["zero"])

    for seed in CFG["seeds"]:
        log = read(work / f"review/training-{seed}.json")
        assert log["step"] == 4 and len(log["logs"]) == 4
        assert (work / f"seed-{seed}/step-2.pt").exists()
    cli.execute(work, "run")
    # An interrupted export after the expensive measurements must reuse clean rows.
    (work / "seed-43/delivered.json").unlink()
    from src import curves

    def must_not_repeat(*a):
        raise AssertionError("attempted to recompute completed point")

    monkeypatch.setattr(curves, "intermediate", must_not_repeat)
    (work / "complete.json").unlink()
    cli.execute(work, "run")
    m = work / "plan.json"
    m.write_text(m.read_text() + " ")
    with pytest.raises(ValueError, match="SHA"):
        delivery.verify(work)


def test_insufficient_support(miniature, monkeypatch):
    runs, bars, p = miniature
    monkeypatch.setitem(CFG, "min_pairs", 10000)
    with pytest.raises(ValueError, match="Insufficient"):
        qualify(runs, bars, p)


def test_resume_wrong_plan_and_damage(miniature, tmp_path):
    _, b, p = miniature
    t = Trial(42, CPU)
    allocate(p)
    t.next(b, p)
    delivery.checkpoint(t, tmp_path, "valid")
    with pytest.raises(ValueError, match="foreign"):
        delivery.resume(t, tmp_path, "other")
    (tmp_path / "step-1.pt").write_bytes(b"X")
    with pytest.raises(ValueError, match="SHA"):
        delivery.resume(t, tmp_path, "valid")


def test_all_measurement_points(monkeypatch, tmp_path):
    """Real schedule of assessments, fewer *generated* examples and steps per epoch."""
    from src import curves, evaluate, trajectory
    from src.scoring import decide
    from src.statistics import dates
    from src.train import ARMS

    rows_per_epoch = 2
    for key in ("marks", "curve_lags", "retained_steps"):
        monkeypatch.setitem(CFG, key, [v // 498 * rows_per_epoch for v in CFG[key]])
    for k, v in dict(
        steps=48,
        min_blocks=2,
        min_effective=3,
        min_products=1,
        min_pairs=1,
        min_pair_products=1,
        reference_step=16,
        per_epoch=2,
        batch=4,
        save_every=1,
        audit_every=8,
        synthetic_cases=8,
        resamples=100,
    ).items():
        monkeypatch.setitem(CFG, k, v)
    cli.validate_budget()
    runs, bars, p = artificial()
    qualify(runs, bars, p)
    allocate(p)
    p["offday"] = address.offday(p["opposite"], bars)
    folder = tmp_path / "review"
    folder.mkdir()
    (tmp_path / "download").mkdir()
    fixed, truth, half = evaluate.fixed_scores(bars, p, folder)
    reports = {}
    for seed in CFG["seeds"]:
        t = Trial(seed, CPU)
        for i in range(49):
            if i:
                t.next(bars, p)
            if i in CFG["marks"]:
                evaluate.watch(t, p, bars)
        report = evaluate.evaluate(t, bars, p, truth, half, folder)
        reports[str(seed)] = report
        for arm in ARMS:
            assert curves.intermediate(t.models[arm], bars, p, truth) == curves.compact(
                report[arm]
            )
        rec = curves.measure(t, bars, p, truth, report, folder, "synthetic")
        assert rec["days"] == dates(p).tolist()
        assert len(rec["points"]) == 14
    plan = dict(
        new_support=dict(clock={"eligible": True}), mandate={"promotion_allowed": False}
    )
    decision = decide(reports, fixed, p, plan)
    trajectory.deliver_curves(tmp_path, p, reports, decision)
    assert len(read(tmp_path / "download/trajectory.json")["simultaneous"]) == 336
    updated = read(tmp_path / "download/trajectory.json")["extra_trends"]
    assert len(updated["simultaneous"]) == 252
    for s in CFG["seeds"]:
        for arm in ARMS:
            stamps = read(folder / f"curve-{s}.json")["points"]
            for k in ("fresh_false", "leaving_false"):
                raw = [r["arms"][arm]["development"]["values"][k] for r in stamps]
                assert updated["simultaneous"][f"{s}/{arm}/{k}/16"][
                    "gap"
                ] == pytest.approx(raw[5] - raw[-1])
    assert (tmp_path / "download/curves.html").read_text().count(
        "<circle "
    ) == 14 * 4 * 70
    saved = folder / "progress-43/2-disjoint.json"
    saved.write_bytes(saved.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA"):
        curves.measure(t, bars, p, truth, report, folder, "synthetic")
