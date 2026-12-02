"""Regression oracles for the v4 review findings. All prices and weights here are synthetic."""

import numpy as np
import pytest
import torch

from src import comparison
from src.common import ROOT, read_json
from src.dataset import Shard, make_shard
from src.metrics import control_comparison, description_errors
from src.objective import optimizer, update
from src.panel import NATURAL_PANEL, panel_score
from src.reconciliation import reconcile
from src.run import check_task_gradients
from src.views import blank_stats, sample
from test_batch import small
from test_audit import synthetic_corpus


def synthetic_shard(path, times, *, clock=None, roll=False, padding=None):
    k = np.arange(len(times))
    close = 100 + 0.05 * k + 4 * (times % 1440 >= 1260)
    op = close - 0.021
    raw = np.column_stack(
        (op, close + 0.1, op - 0.1, close, 1 + k % 11, 600 + k, 601 + k)
    )
    if padding is not None:
        raw[padding] = [100, 100, 100, 100, 0, 500, 500]
    days = np.array(["2023-06-30", "2023-07-03"], dtype="datetime64[D]").astype(int)
    make_shard(
        path,
        {"id": 0, "symbol": "SHFE.ag2309", "product": "ag", "contract": "ag2309"},
        times,
        raw,
        times if clock is None else clock,
        days,
        np.array([1, 1 + int(roll)]),
    )
    return Shard(path)


@pytest.mark.parametrize("boundary", ["scheduled", "roll", "unwitnessed", "padding"])
def test_friday_night_has_price_link_only_when_witnessed_and_same_regime(
    tmp_path, boundary
):
    day = int(np.datetime64("2023-06-30", "m").astype(int))
    times = day + np.r_[np.arange(840, 900), np.arange(1260, 1290)]
    clock = np.delete(times, 59) if boundary == "unwitnessed" else times
    sh = synthetic_shard(
        tmp_path / "data",
        times,
        clock=clock,
        roll=boundary == "roll",
        padding=59 if boundary == "padding" else None,
    )
    ok = boundary == "scheduled"
    b = sh.bars[0]
    assert b["price_link"][60] == ok and not b["link"][60]
    s = sample(sh, 80, blank_stats())
    assert bool(s.x[60, 9]) == ok and s.previous[60] == -1 and np.isnan(s.target[60, 1])
    assert not sh.flags[80, 5] and not sh.flags[80, 7]
    if ok:
        got = s.x[60, 0] * np.exp(s.x[60, 8])
        assert got == pytest.approx(np.log(b["v"][60, 0] / b["v"][59, 3]), abs=2e-7)
        assert s.reachable[59] and s.x[61, 27] == 1
        masked = sample(sh, 80, blank_stats(), [52])
        assert not masked.x[60, 9] and masked.x[60, 18]
    else:
        assert not s.reachable[59]


def test_shared_open_locates_masked_window_without_reading_truth(tmp_path):
    day = int(np.datetime64("2023-06-30T09:00", "m").astype(int))
    sh = synthetic_shard(tmp_path / "data", day + np.arange(30))
    s = sample(sh, 29, blank_stats(), [7, 18])
    assert np.array_equal(s.slot[:29], 15 - (np.arange(28, -1, -1) % 16))
    assert s.x[15, 10] and not s.x[15, 9] and s.reachable[15]
    assert s.visible_close[15] == pytest.approx(
        np.log(sh.bars[0]["v"][15, 3] / s.anchor), abs=2e-7
    )


@pytest.mark.parametrize("seed", [42, 43])
def test_all_five_conditioning_matrices_share_semantic_columns(seed):
    a = small("P2", blank_stats(), seed)
    b = small("P3", blank_stats(), seed)
    for m, n in zip(a.encoder.parameters(), b.encoder.parameters()):
        assert torch.equal(m, n)
    for x, y in zip(
        [a.describe[0], *(g.cond for g in a.history.blocks)],
        [b.describe[0], *(g.cond for g in b.history.blocks)],
    ):
        assert torch.equal(x.weight[:, :-160], y.weight[:, 160:]) and torch.equal(
            x.bias, y.bias
        )
        assert torch.equal(x.weight[:, -160:], y.weight[:, :160])


def test_preflight_detects_disconnected_description_encoder(tmp_path):
    c = synthetic_corpus(tmp_path)
    stats = blank_stats()
    m = small("P2", stats)
    hook = m.describe.register_forward_pre_hook(
        lambda module, args: (args[0].detach(),)
    )
    info = update(
        m, optimizer(m), c, stats, 42, 1, 1000, quotas=(1, 1, 1), measure_gradients=True
    )
    hook.remove()
    assert info["weighted_gradient_gram"][2][2] > 0
    assert info["encoder_gradient_gram"][2][2] == 0
    with pytest.raises(ValueError, match="encoder_gradient"):
        check_task_gradients(info)


def test_physical_failure_saturation_and_common_denominator():
    pred = np.zeros(18)
    truth = pred.copy()
    pred[[4, 5, 10]] = [np.inf, -np.inf, 40.0]
    truth[10] = 35
    err, failed, clipped = description_errors(pred, truth, blank_stats())
    assert failed.sum() == 2 and np.isnan(err[[4, 5]]).all()
    assert clipped.sum() == 1 and clipped[10]
    assert err[10] == pytest.approx(np.expm1(35) - np.expm1(32))
    r = control_comparison(
        np.array([0.0, np.nan, np.nan]),
        np.array([1.0, 90.0, np.inf]),
        np.zeros(3),
        np.ones(3),
        np.array([0.25, 0.5, 0.25]),
        np.array([1, 0, 1], bool),
    )
    assert r == {
        "eligible": 3,
        "common": 2,
        "eligible_weight": 1.0,
        "common_weight": 0.5,
        "control_mse": None,
        "model_mse": None,
        "model_failed": 1,
        "control_failed": 1,
    }


def test_complete_partition_requires_every_child_and_counts_field_failures(tmp_path):
    day = int(np.datetime64("2023-06-30T09:00", "m").astype(int))
    sh = synthetic_shard(tmp_path / "data", day + np.arange(5))
    s = sample(sh, 4, blank_stats())
    y = s.target.copy()
    y[2, 5] = np.log1p(s.physical[2, 4] + 4)
    rep = reconcile(s, y)["5m_from_1m"]
    assert rep["complete_partitions"] == 1 and rep["support"] == [1] * 7
    assert [rep["mae"][k][4] for k in range(3)] == pytest.approx([0, 4, 4])
    y[2, 5] = np.inf
    assert [x[4] for x in reconcile(s, y)["5m_from_1m"]["failed"]] == [0, 1, 1]
    s.geom[2, 4] = 0
    assert reconcile(s, y)["5m_from_1m"]["complete_partitions"] == 0


def test_controls_cannot_see_empty_key_context(tmp_path):
    from src.frozen import flattened

    c = synthetic_corpus(tmp_path)
    s = sample(c.shard(0), 100, blank_stats())
    s.valid[50] = False
    before = flattened(s)
    s.x[50] += 123
    s.context[50] += 900
    np.testing.assert_array_equal(before, flattened(s))


def test_natural_weights_count_invalid_predictions_as_misses():
    rows = [{"truth": c} for c in (-1, 0, 1)]
    result = panel_score(rows, [-1, 0, None], NATURAL_PANEL)
    pop = read_json(NATURAL_PANEL)["population"]
    assert result["minute_accuracy"] == pytest.approx(1 - pop["1"] / sum(pop.values()))
    assert (
        result["recall"] == [1, 1, 0]
        and result["estimated_failed_minutes"][2] == pop["1"]
    )


def test_shared_block_interval_trigger_and_insufficient_support():
    rules = read_json(ROOT / "configs/protocol.json")["comparison"]
    cfg = {**rules["development_blocks"], "replicates": 399}
    rng = np.random.default_rng(771)
    dim = len(comparison.COMPONENTS) + 18
    base = rng.uniform(1, 2, (320, dim))
    other = base * (0.88 + rng.normal(0, 0.01, base.shape))
    weeks = np.repeat(np.arange(80), 4)

    def score(candidate):
        return [
            comparison.paired_statistics(base, candidate, weeks, k, cfg) for k in (4, 8)
        ]

    cases = score(other)
    both = {"42": cases, "43": cases}
    result = comparison.interpret(both, {"42": [], "43": []}, rules)
    assert (
        result["research_relative_criteria_met"]
        and not result["conditional_direct_heads"]
    )
    other[:, len(comparison.COMPONENTS) :] *= 1.5
    cases = score(other)
    result = comparison.interpret(
        {"42": cases, "43": cases}, {"42": [], "43": []}, rules
    )
    assert (
        not result["research_relative_criteria_met"]
        and result["conditional_direct_heads"]
    )
    short = comparison.paired_statistics(base[:5], other[:5], weeks[:5], 4, cfg)
    assert short["metrics"]["R"]["simultaneous_95"] is None
    identical = score(base)
    assert identical[0]["metrics"]["R"]["simultaneous_95"] is None


def test_conditional_readout_resumes_and_scores_same_endpoints(tmp_path):
    from src.direct_probe import run_probe

    c = synthetic_corpus(tmp_path)
    opts = {"steps": 2, "seed": 315, "width": 12, "endpoints_per_step": 2, "lr": 0.0002}
    pairs = {0: [(0, 75), (0, 99), (0, 130)], 2: [(1, 75), (1, 99)]}
    rng = np.random.default_rng(2)
    z = {k: rng.normal(size=(len(rows), 8)).astype("f4") for k, rows in pairs.items()}
    out = tmp_path / "probe"
    for _ in range(2):
        run_probe(out, pairs, z, c, blank_stats(), opts, "cpu", lambda: None)
        report = read_json(out / "development.json")
        assert (
            np.isfinite(report["R"])
            and [(r["source"], r["row"]) for r in report["cases"]] == pairs[2]
        )


def test_tail_is_p95_across_endpoints_not_mean_of_endpoint_errors():
    cfg = read_json(ROOT / "configs/protocol.json")["comparison"]["development_blocks"]
    values = np.ones((100, len(comparison.COMPONENTS) + 18))
    k = comparison.COMPONENTS.index("p95_high")
    values[:, k] = np.arange(1, 101)
    result = comparison.paired_statistics(
        values, 2 * values, np.arange(100), 1, {**cfg, "replicates": 80}
    )
    stat = result["metrics"]["p95_high"]
    assert stat["P2"] == 95 and stat["P3"] == 190 and stat["change"] == 1


def test_clean_restore_replays_saved_values_and_checks_optimizer(tmp_path, monkeypatch):
    from src import assets, replay
    from src.common import digest, identity, json_file

    stats = blank_stats()
    cache = tmp_path / "cache"
    cache.mkdir()
    c = synthetic_corpus(cache)
    json_file(cache / "scales.json", {"fixture": True})
    folder = tmp_path / "run"
    release = {"release_sha256": "test"}
    scales = digest(cache / "scales.json")
    refs = {}
    for arm in ("P2", "P3"):
        m = small(arm, stats)
        opt = optimizer(m)
        trace = update(m, opt, c, stats, 42, 1, 100, quotas=(1, 1, 1))
        rid = identity([release, scales, arm, "preflight"])
        assets.save_checkpoint(folder / arm, m, opt, 1, [trace], rid)
        s = sample(c.shard(0), 270, stats)
        with torch.no_grad():
            z = m.encode(s)
            pred = m.read(
                z, s.query, s.period, s.current, s.block, s.slot, np.array([7, 8])
            )[0]
        refs[arm] = {
            "replay_reference": {
                "source": 0,
                "row": 270,
                "indices": [7, 8],
                "state_sha256": replay.tensor_hash(z),
                "readout_sha256": replay.tensor_hash(pred),
            }
        }

    def save():
        json_file(
            folder / "preflight.json",
            {"release": release, "scales": scales, "arms": refs},
        )

    save()
    monkeypatch.setattr(replay, "release_id", lambda **kw: release)
    monkeypatch.setattr(replay, "ready_data", lambda path: (c, stats))
    monkeypatch.setattr(replay, "device_setup", lambda: "cpu")
    monkeypatch.setattr(
        replay, "new_model", lambda arm, st, seed, dev: small(arm, st, seed)
    )
    assert all(r["optimizer_states"] > 0 for r in replay.replay(cache, folder).values())
    refs["P2"]["replay_reference"]["readout_sha256"] = "wrong"
    save()
    with pytest.raises(ValueError, match="Fresh-process"):
        replay.replay(cache, folder)
