"""Budget and diagnostic regression checks. All histories are synthetic."""

import numpy as np
import pytest
import torch
from src.cli import budget, validate_budget
from src.curves import PRIMARY
from src.identity import CFG
from src.train import ARMS, Trial, fingerprint
from src.trajectory import diagnose, label, trajectory


def test_exposure_starts_like_eight_epochs():
    from src.panel import cycle, exposure

    # Direct old sampler. A larger initial rng draw changes the mask and role.
    pool = np.column_stack(
        [np.arange(16), np.arange(16), np.zeros(16), np.arange(16)]
    ).astype("i8")
    old = CFG.copy()
    try:
        CFG.update(per_epoch=2, reference_step=16)
        for seed in CFG["seeds"]:
            rng = np.random.default_rng(seed + 38001)
            uses = np.zeros(len(pool), dtype="i8")
            idx = np.concatenate([cycle(pool, rng, 8, uses) for _ in range(8)])
            side = rng.integers(0, 2, size=len(pool), dtype="u1")
            role = np.empty(idx.shape, dtype="u1")
            for i, group in enumerate(idx):
                role[i] = side[group]
                side[group] ^= 1
            mask = rng.integers(0, 2, size=(*idx.shape, 64), dtype="u1")
            actual = exposure(pool, seed, CFG["epochs"] * 2, 8)
            for a, b in zip(actual, (idx, role, mask), strict=True):
                np.testing.assert_array_equal(a[:16], b)
            for i in range(16):
                assert (np.diff(actual[1][actual[0] == i].astype(int)) != 0).all()
    finally:
        CFG.update(old)


def test_schedule_costs_and_invalid_mark(monkeypatch):
    validate_budget()
    p = {
        k: range(512)
        for k in ("single", "opposite", "pairs", "turn", "fit", "calibration")
    }
    probe = dict(
        seconds=[0.001],
        update_p90=0.01,
        fit_seconds=0.001,
        broad_seconds=0.002,
        turn_seconds=0.002,
        checkpoint=0.025,
        packing=0.05,
        stream=0.0002,
    )
    pilots = {s: probe.copy() for s in CFG["seeds"]}
    a = budget(p, pilots)
    assert len(CFG["marks"]) == 14 and a["model_passes"] == 106
    pilots[43]["turn_seconds"] = 0.01
    assert budget(p, pilots)["guarded_hours"] > a["guarded_hours"]
    pilots[43]["turn_seconds"] = 300
    with pytest.raises(RuntimeError, match="budget"):
        budget(p, pilots)
    monkeypatch.setitem(CFG, "marks", CFG["marks"][1:])
    with pytest.raises(ValueError, match="schedule"):
        validate_budget()


def test_snapshots_are_not_aliases():
    t = Trial(42, torch.device("cpu"))
    t.capture()
    with torch.no_grad():
        t.models["prior"].stem.bias.add_(1.0)
    assert (
        fingerprint(t.replay_point(0, "prior"))
        == t.init
        != fingerprint(t.models["prior"])
    )
    t.snapshots[0]["prior"]["params"]["stem.bias"] += 1.0
    with pytest.raises(ValueError, match="fingerprint"):
        t.replay_point(0, "prior")


def test_block_changes_and_correct_direction(monkeypatch):
    days = np.arange(27)
    series = {}
    rng = np.random.default_rng(987)
    monkeypatch.setitem(CFG, "resamples", 500)
    for seed in CFG["seeds"]:
        points = []
        for step in CFG["marks"]:
            arms = {}
            for arm in ARMS:
                values = {}
                influence = {}
                for k in PRIMARY:
                    v = rng.normal(size=len(days))
                    influence[k] = (v - v.mean()) * 0.00001
                    base = (
                        0.5
                        if step < CFG["steps"]
                        else (0.55 if arm == "disjoint" else 0.52)
                    )
                    values[k] = 1 - base if k == "false" else base
                arms[arm] = dict(development=dict(values=values, influence=influence))
            points.append(dict(step=step, arms=arms))
        series[str(seed)] = dict(days=days.tolist(), seed=seed, points=points)
    out = trajectory(series, days)
    assert len(out["simultaneous"]) == 336
    for k in PRIMARY:
        assert out["summary"]["disjoint"][k]["late"] == "gain"
        assert out["simultaneous"][f"42/disjoint_minus_prior/{k}/3984"][
            "gap"
        ] == pytest.approx(0.03)
    series["42"]["points"][0]["arms"].pop("prior")
    with pytest.raises(ValueError, match="missing trajectory"):
        trajectory(series, days)


def test_ambiguous_is_not_a_plateau():
    assert (
        label(dict(gap=0.0, half_width=0.02, informative=True, lo=-0.02, hi=0.02))
        == "unresolved"
    )
    assert label(dict(gap=0.0, half_width=0.0, informative=False)) == "unresolved"
    assert (
        label(dict(gap=0.0, half_width=0.009, informative=True, lo=-0.009, hi=0.009))
        == "within_band"
    )
    assert (
        label(dict(gap=-0.02, half_width=0.01, informative=True, lo=-0.03, hi=-0.01))
        == "loss"
    )
    trends = {
        "summary": {
            "disjoint": {k: dict(late="within_band") for k in ("local", "full")}
        }
    }
    decision = dict(
        simultaneous={},
        checks={str(s): dict(local=False, full=False) for s in CFG["seeds"]},
    )
    for s in CFG["seeds"]:
        for k in ("local", "full"):
            for ref in ("prior", "aligned"):
                decision["simultaneous"][f"{s}_{k}_{ref}"] = dict(
                    hi=0.04, informative=True, half_width=0.02
                )
    assert diagnose(trends, decision)["local"]["state"] == "unresolved"
    for s in CFG["seeds"]:
        decision["simultaneous"][f"{s}_local_prior"]["hi"] = 0.029
    assert diagnose(trends, decision)["local"]["state"] == "limited_at_locked_budget"
    trends["summary"]["disjoint"]["local"]["late"] = "gain"
    assert diagnose(trends, decision)["local"]["state"] == "late_gain"
