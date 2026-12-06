"""A synthetic parent/child restart through the production training and packaging paths."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from src import assets, evaluation, parent, runtime, train, training
from src.common import digest, identity, json_file, read_json
from src.dataset import Corpus, make_shard
from src.decision import paired, verdict
from src.model import Embedding
from src.runtime import panel_fingerprint, save_prices
from src.sampling import TrainingCorpus
from src.views import blank_stats

CPU = torch.device("cpu")
torch.set_num_threads(1)


def synthetic(path, change=False):
    times = int(np.datetime64("2022-07-04T21:00", "m").astype(int)) + np.arange(330)
    k = np.arange(len(times))
    close = 100 + 0.008 * k + 0.05 * np.sin(0.61 * k)
    close[1::6] = close[:-1:6]
    op = np.r_[close[0], close[:-1]] + 0.006 * np.cos(k)
    bars = np.column_stack(
        (
            op,
            np.maximum(op, close) + 0.02,
            np.minimum(op, close) - 0.03,
            close,
            k % 17,
            k + 400,
            k + 403,
        )
    )
    if change:
        for i in (248, 268):
            bars[i : i + 8, :4] *= 1.031
            bars[i : i + 8, 4:] += 33
    path.mkdir()
    groups, _ = make_shard(
        path / "s0000",
        dict(id=0, product="ag", contract="SHFE.ag202312", symbol="SHFE.ag2312"),
        times,
        bars,
        times,
        np.unique(times // 1440),
        np.ones_like(np.unique(times // 1440)),
    )
    (path / "catalogue.json").write_text(json.dumps({"groups": groups}))
    return TrainingCorpus(Corpus(path), {"0": 0.01})


@pytest.mark.parametrize("variant", ["control", "memory", "order", "combined"])
def test_continuation_resume_and_replay(tmp_path, monkeypatch, variant):
    pstep = 16384
    cfg = train.CFG
    for k, v in dict(
        parent_step=pstep,
        steps=pstep + 2,
        save_every=1,
        primary_per_task=3,
        writer_hidden=64,
    ).items():
        monkeypatch.setitem(cfg, k, v)
    assert cfg["continuation_lr"] == pytest.approx(0.0002 * 0.1)
    corpus = synthetic(tmp_path / "cache")
    sh = corpus.shard(0)
    times = sh.time.copy() + 126 * 1440
    days = np.unique(times // 1440)
    make_shard(
        tmp_path / "cache/s0001",
        dict(id=1, product="ag", contract="SHFE.ag202312", symbol="SHFE.ag2312"),
        times,
        sh.bars[0]["v"].copy(),
        times,
        days,
        np.ones_like(days),
    )
    val = corpus.shard(1)
    panel = {
        "decision": [
            [1, i, int((val.trade_day[i] + 3) // 7)] for i in (220, 256, 290, 322)
        ],
        "tick_by_source": {"1": 0.01},
    }
    monkeypatch.setattr(evaluation, "panel", lambda: panel)
    monkeypatch.setattr(
        evaluation, "snapshot", lambda: {"files": [{"product": "ag"}] * 2}
    )
    stats = blank_stats()
    tensors = training.device_stats(
        stats, {"turn_class_weights": [1] * 3, "price_scale": 0.005}, CPU
    )

    def net(arm, seed, stats, device):
        m = Embedding(arm, stats, seed, width=48, heads=4, cue=16, read_width=32).to(
            device
        )
        return m, training.make_optimizer(m)

    monkeypatch.setattr(runtime, "network", net)
    monkeypatch.setattr(parent, "network", net)
    code = tmp_path / "source"
    code.mkdir()
    json_file(code / "release.json", {"files": {}})
    monkeypatch.setattr(assets, "ROOT", code)
    release = assets.release_id(False)
    monkeypatch.setitem(cfg, "parent_release", release)
    original = tmp_path / "original"
    original.mkdir()
    meta = dict(arm="moe", seed=42, micro=2, release=release)
    rid = identity(meta)
    m, opt = net("moe", 42, stats, CPU)
    # Put real nonzero AdamW moments into a compact synthetic archive.
    items, sig = training.draw_step(corpus, stats, 42, pstep, count=3)
    training.update(
        m, opt, items, tensors, pstep, {**cfg, "parent_step": pstep - 1}, 2, CPU
    )
    s, arr = evaluation.evaluate(m, corpus, stats, cfg, CPU)
    monkeypatch.setitem(cfg, "panel_sha256", panel_fingerprint(arr))
    assets.save_checkpoint(original, m, opt, pstep, {"exposure": sig}, rid)
    json_file(original / "run.json", meta)
    json_file(original / "scores.json", s)
    save_prices(original / "endpoint-evidence.npz", arr)
    json_file(
        original / "complete.json",
        dict(
            run=rid,
            steps=pstep,
            exposure=sig,
            prices=digest(original / "endpoint-evidence.npz"),
            scores=digest(original / "scores.json"),
        ),
    )
    archive = assets.export_run(original, tmp_path / "parents")
    pin = dict(
        run=rid,
        sha256=digest(archive),
        name=archive.name,
        exposure=sig,
        four_hits=s["four_hits"],
        turn_hits=s["interior"]["hits"],
    )
    monkeypatch.setitem(cfg, "parents", {"42": pin, "43": pin})
    source_hash = digest(archive)
    kwargs = (archive.parent, release, corpus, stats, CPU)
    with pytest.raises(ValueError, match="Parent identity"):
        parent.initialize(tmp_path / "wrong", 43, *kwargs)
    assert not (tmp_path / "wrong").exists()
    child = tmp_path / "child"
    childmeta = parent.initialize(child, 42, *kwargs, variant)
    assert parent.initialize(child, 42, *kwargs, variant) == childmeta
    assert childmeta["micro"] == 2
    sibling = tmp_path / "uninterrupted"
    shutil.copytree(child, sibling)
    child_model, child_opt = runtime.child_network(childmeta, stats, CPU)
    s0, _ = assets.load_checkpoint(
        child, "last", child_model, child_opt, identity(childmeta)
    )
    assert s0 == pstep
    for key, value in m.state_dict().items():
        torch.testing.assert_close(value, child_model.state_dict()[key], rtol=0, atol=0)
    for a, b in zip(opt.state.values(), child_opt.state.values(), strict=True):
        for field in ("exp_avg", "exp_avg_sq", "step"):
            torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)
    args = (childmeta, corpus, stats, tensors, CPU)
    expected = train.progress(sibling, *args)
    actual_update = train.update
    calls = []

    def interrupt(model, opt, items, st, step, *args):
        calls.append(step)
        if step == pstep + 2:
            raise KeyboardInterrupt
        return actual_update(model, opt, items, st, step, *args)

    monkeypatch.setattr(train, "update", interrupt)
    with pytest.raises(KeyboardInterrupt):
        train.progress(child, *args)
    assert calls == [pstep + 1, pstep + 2]
    assert read_json(child / "checkpoints.json")["last"]["step"] == pstep + 1
    monkeypatch.setattr(train, "update", actual_update)
    result = train.progress(child, *args)
    assert train.progress(child, *args) == result
    assert (
        result["exposure"] == expected["exposure"]
        and result["scores"] == expected["scores"]
    )
    with (
        np.load(child / "endpoint-evidence.npz") as got,
        np.load(sibling / "endpoint-evidence.npz") as ref,
    ):
        for k in got.files:
            np.testing.assert_array_equal(got[k], ref[k])
    rec = assets.stage_export(child, tmp_path / "download", "complete.json")
    restored = assets.restore_package(rec["file"], tmp_path / "restored")
    monkeypatch.setattr(assets, "ROOT", restored / "experiment")
    train.replay(restored / "run", corpus, stats, CPU)
    proof = dict(
        package=Path(rec["file"]).name,
        sha256=rec["verified_sha256"],
        restored_prices_exact=True,
    )
    json_file(child / "replay-receipt.json", proof)
    train.release_duplicate(child, tmp_path / "download", childmeta, proof)
    assert train.archived_completion(child, tmp_path / "download", childmeta) == (
        result,
        proof,
    )
    assert (
        restored / "run" / read_json(child / "checkpoints.json")["last"]["path"]
    ).is_file()
    assert digest(archive) == source_hash
    with (
        np.load(child / "parent-prices.npz") as a,
        np.load(child / "endpoint-evidence.npz") as b,
    ):
        comparison = paired(42, s, read_json(child / "scores.json"), a, b, cfg)
        assert (
            comparison["baseline_step"] == pstep
            and comparison["final_step"] == pstep + 2
        )
        mixed = dict(b)
        mixed["row"] = b["row"][::-1]
        with pytest.raises(AssertionError):
            paired(42, s, s, a, mixed, cfg)
    with pytest.raises(ValueError):
        verdict({"42": comparison}, [42, 43])


def test_progress_thresholds_without_new_quotes():
    from copy import deepcopy

    cfg = train.CFG
    week_ids = list(map(str, range(11)))
    inside = dict(
        turns=10781,
        hits=1000,
        called=5000,
        false=4000,
        weekly={k: [80, 10] for k in week_ids},
        price_at_turn={"hits_with_either_leg_below_half_tick": 100},
    )
    before = dict(
        windows=512,
        bars=32768,
        interior=inside,
        seam={"turns": 1123, "false": 100},
        four_hits=2000,
        four_by_week={k: [64, 10] for k in week_ids},
        flat_false=0.3,
        level_rmse_bp=10,
        price_mae=[0.001] * 4,
        price_over_flat=[0.5] * 4,
        span_fraction=0.8,
        correlation=0.9,
        direction=0.58,
    )
    after = deepcopy(before)
    after["four_hits"] += 1639
    after["interior"].update(hits=1540, called=5540)
    for k in week_ids[:8]:
        after["interior"]["weekly"][k][1] += 1
        after["four_by_week"][k][1] += 1
    public = {k: np.zeros(1) for k in cfg["panel_keys"]}
    public.update(tick=np.ones(1), truth=np.full((1, 64, 4), 100.0))
    public["price"] = public["truth"].copy()
    public["price"][:, :, 1] += 1.0

    def compare_to(current, quotes=public):
        return paired(42, before, current, public, quotes, cfg)

    hit = compare_to(after)
    assert hit["pass"] and hit["thresholds"] == [1639, 540] and hit["wins"] == 8
    assert not hit["absolute_quality"]["absolute_direction"]
    second = dict(hit, seed=43)
    assert verdict({"42": hit, "43": second}, [42, 43]) == "paired_progress"
    worse = dict(public, price=public["price"].copy())
    worse["price"][:, :, 1] += 0.06
    assert not compare_to(after, worse)["checks"]["range_error"]
    after["four_hits"] -= 1
    miss = compare_to(after)
    assert not miss["pass"]
    assert verdict({"42": miss, "43": second}, [42, 43]) == "partial_gains_below_gate"
    assert (
        verdict(
            {
                "42": dict(hit, **{"pass": False, "gains": [0, -2]}),
                "43": dict(second, **{"pass": False, "gains": [-1, 0]}),
            },
            [42, 43],
        )
        == "no_primary_gain"
    )
