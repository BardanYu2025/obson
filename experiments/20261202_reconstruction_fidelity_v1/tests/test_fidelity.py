import copy
import numpy as np
import pytest
import torch

from src import train
from src.common import read_json
from src.monitor import aggregate, assess, score_window, select
from src.objective import optimizer, update
from src.path_loss import eligible_slots, fit_path_scales, linked_pairs, path_loss
from src.views import blank_stats, sample
from synthetic_market import small


def test_gap_and_missing_support():
    t = np.array([3, 4, 6, 7, 8, 9, 10, 120])
    np.testing.assert_array_equal(linked_pairs(t, 1), [0, 2, 3, 4, 5])
    np.testing.assert_array_equal(linked_pairs(t, 4), [2])


def test_flat_reversal_and_oracle(corpus):
    s = sample(corpus.shard(0), 300, blank_stats())
    ix = eligible_slots(s)
    assert len(ix) == 64 and np.all(s.age[ix] > 0)
    oracle = torch.tensor(s.target[ix][:, [0, 2, 3, 4, 5, 6, 7]])
    sc = torch.full((6,), 0.001, dtype=torch.double)
    assert path_loss(oracle, s, ix, sc).item() < 1e-18
    flat = torch.zeros_like(oracle).requires_grad_()
    loss = path_loss(flat, s, ix, sc)
    loss.backward()
    assert (
        loss > 0 and torch.isfinite(flat.grad).all() and flat.grad[:, 0].abs().sum() > 0
    )
    assert path_loss(oracle.flip([0]), s, ix, sc) > 0
    assert path_loss(flat[:0], s, ix[:0], sc) == 0
    altered = copy.deepcopy(s)
    altered.physical[s.current] = 1e12
    assert path_loss(flat, s, ix, sc) == path_loss(flat, altered, ix, sc)


@pytest.mark.parametrize("arm", ["P2", "P3"])
def test_paired_draws_and_dense_gradients(corpus, arm):
    stats = blank_stats()
    m = small(arm, stats)
    other = copy.deepcopy(m)
    sc = torch.tensor(fit_path_scales(corpus, 4, 1847)["sd"])
    original = update(
        m, optimizer(m), corpus, stats, 42, 1, 5000, quotas=(3, 2, 3), microbatch=3
    )
    dense = update(
        other,
        optimizer(other),
        corpus,
        stats,
        42,
        1,
        5000,
        quotas=(3, 2, 3),
        microbatch=3,
        path_scales=sc,
    )
    assert (
        original["exposure"] == dense["exposure"]
        and dense["description_counts"] == original["description_counts"]
    )
    assert dense["path_slots"] > 0 and dense["path_auxiliary"] > 0
    np.testing.assert_allclose(
        np.subtract(dense["loss"], original["loss"]),
        [dense["path_auxiliary"], 0, 0],
        rtol=1e-5,
        atol=1e-6,
    )
    assert not torch.equal(m.encoder.stem.weight, other.encoder.stem.weight)


def test_score_perfect_flat_corrupt_and_missing(corpus):
    s = sample(corpus.shard(0), 300, blank_stats())
    data = {
        "period": s.period,
        "age": s.age,
        "truth": s.target,
        "geom": s.geom,
        "physical": s.physical,
        "anchor": s.anchor,
        "deployed": s.target.copy(),
        "before_correction": s.target.copy(),
    }
    good = score_window(data)
    scores = aggregate([good])
    assert scores["passes"] == [True] * 4
    assert scores["median_span"] == pytest.approx(1)
    data["deployed"][:, 0] = 0
    assert not any(aggregate([score_window(data)])["passes"])
    data["deployed"][eligible_slots(s)[0], 0] = np.nan
    with pytest.raises(ValueError):
        score_window(data)
    data["truth"][eligible_slots(s)[0], 0] = np.nan
    assert score_window(data)["eligible_slots"] == 63


def test_selection_requires_every_arm_seed():
    keys = [(a, s) for a in ["P2", "P3"] for s in [42, 43]]
    base = {
        k: {
            "deployed": {"passes": [True] * 4, "ohlc_to_flat": [0.6] * 4},
            "support": "same",
            "guards": {"R": 1.0},
        }
        for k in keys
    }
    worse = copy.deepcopy(base)
    worse[keys[-1]]["deployed"]["passes"][0] = False
    ok = assess(base, base)
    partial = assess(worse, base)
    assert ok["pass"] and not partial["pass"]
    assert select({"original": ok, "path64": ok}) == "original"
    assert select({"original": partial, "path64": ok}) == "path64"
    worse[keys[1]]["guards"]["R"] = 1.12
    assert select({"original": assess(worse, base)}) is None


def test_state_identity_from_zero():
    cfg = train.STUDY
    assert cfg["source_weights"] == [] and "checkpoint" not in cfg
    assert 2 * 2 * 2 * cfg["stage"] + 2 * 2 * (cfg["cap"] - cfg["stage"]) == 32000


def test_resume_and_stage_export(tmp_path, corpus, monkeypatch):
    from src.assets import load_checkpoint

    stats = blank_stats()
    monkeypatch.setitem(train.STUDY, "checkpoint_every", 1)
    monkeypatch.setitem(train.STUDY, "monitor_every", 1)
    monkeypatch.setattr(
        train, "initialize", lambda arm, seed, stats, device: build_small(arm, stats)
    )

    def build_small(arm, stats):
        m = small(arm, stats)
        return m, optimizer(m), "fixture"

    def small_update(model, opt, corpus, stats, seed, step, total, **kw):
        return update(
            model, opt, corpus, stats, seed, step, total, quotas=(2, 1, 1), **kw
        )

    monkeypatch.setattr(train, "update", small_update)

    def watch(model, corpus, stats, folder):
        value = {"deployed": {"sample": 1}}
        train.json_file(folder / "metrics.json", value)
        return value

    monkeypatch.setattr(train, "monitor", watch)
    monkeypatch.setattr(train, "stage_export", lambda *a, **kw: None)

    def run(work, n, r="test"):
        return train.train_to(
            corpus,
            stats,
            work,
            tmp_path / "exports",
            {"id": r},
            "cpu",
            "path64",
            "P2",
            42,
            n,
        )

    first = run(tmp_path / "a", 1)
    full = run(tmp_path / "a", 2)
    one = run(tmp_path / "b", 2)
    assert first["step"] == 1 and full["questions_chain"] == one["questions_chain"]
    weights = []
    for name in ("a", "b"):
        fold = train.run_folder(tmp_path / name, "path64", "P2", 42)
        model = small("P2", stats)
        step, trace = load_checkpoint(
            fold, "last", model, None, read_json(fold / "run.json")["run"]
        )
        assert step == len(trace) == 2
        weights.append(model.state_dict())
    for k in weights[0]:
        torch.testing.assert_close(weights[0][k], weights[1][k], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Foreign"):
        run(tmp_path / "a", 2, "foreign")


def test_state_exchange_uses_only_learned_coordinates(corpus, monkeypatch):
    from src import monitor as mon
    from src.objective import readings

    s = blank_stats()
    panel = [{"source": 0, "row": t} for t in (290, 300)]
    monkeypatch.setattr(
        mon, "PANEL", {"cases": panel, "learned_state_exchange_pairs": [[0, 1]]}
    )
    for arm in ("P2", "P3"):
        model = small(arm, s)
        states, windows = [], []
        for a in panel:
            example = sample(corpus.shard(0), a["row"], s)
            ix = eligible_slots(example)
            with torch.no_grad():
                z = model.encode(example)
                p, q, _ = readings(model, z, example, ix)
            states.append(z[0].numpy())
            windows.append(
                score_window(
                    {
                        "period": example.period[ix],
                        "age": example.age[ix],
                        "truth": example.target[ix],
                        "physical": example.physical[ix],
                        "geom": example.geom[ix],
                        "anchor": example.anchor,
                        "deployed": p.numpy(),
                        "before_correction": q.numpy(),
                    }
                )
            )
        actual = mon.state_diagnostic(model, corpus, s, states, windows)
        assert len(actual["paired_windows"]) == 2 and actual["matched"] == aggregate(
            windows
        )
        mixed = mon.exchange_learned(arm, states[0], states[1])
        boundary = 160 if arm == "P3" else 0
        np.testing.assert_equal(mixed[:boundary], states[0][:boundary])
        np.testing.assert_equal(mixed[boundary:], states[1][boundary:])


@pytest.mark.parametrize("pass_early,expected", [(False, 12), (True, 8)])
def test_matrix_from_scratch_and_common_budget(
    tmp_path, monkeypatch, pass_early, expected
):
    calls = []

    def fake(corpus, stats, work, download, release, device, recipe, arm, seed, step):
        calls.append((recipe, arm, seed, step))
        folder = train.run_folder(work, recipe, arm, seed)
        g = [True] * 4 if pass_early or step == 5000 else [True, False, False, False]
        score = {
            "guards": {"R": 1.0},
            "support": "common",
            "deployed": {
                "passes": g,
                "ohlc_to_flat": [0.6 if recipe == "original" else 0.5] * 4,
            },
        }
        for i in (1000, step):
            train.json_file(folder / f"monitor-{i}" / "metrics.json", score)
        return {"initial": f"{arm}-{seed}", "questions_chain": f"{seed}-{step}"}

    monkeypatch.setattr(train, "train_to", fake)
    train.matrix(None, None, tmp_path, tmp_path / "download", {}, None)
    assert len(calls) == expected
    d = read_json(tmp_path / "decision.json")
    assert (
        d["choice"] == ("original" if pass_early else "path64")
        and d["status"] == "validation_passed"
    )
    assert d["evaluated_step"] == (3000 if pass_early else 5000)
