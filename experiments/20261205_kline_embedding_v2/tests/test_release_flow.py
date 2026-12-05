"""Exercise the frozen runner's checkpoint, final-only panel and clean archive replay."""

import json

import numpy as np

from src import assets, evaluation, train, training
from src.common import digest, read_json
from src.dataset import make_shard
from src.views import blank_stats
from test_experiment import CPU, small, synthetic


def test_normal_arm_retry_and_archive_replay(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    cache = tmp_path / "cache"
    corpus = synthetic(cache)
    shard = corpus.shard(0)
    # A disjoint synthetic calendar partition for the decision panel.
    t = shard.time.copy() + 126 * 1440
    bars = shard.bars[0]["v"].copy()
    make_shard(
        cache / "s0001",
        dict(id=1, product="ag", contract="SHFE.ag202312", symbol="SHFE.ag2312"),
        t,
        bars,
        t,
        np.unique(t // 1440),
        np.ones_like(np.unique(t // 1440)),
    )
    val = corpus.shard(1)
    rows = [220, 256, 290, 322]

    def points(sh, sid):
        return {
            "decision": [[sid, r, int((sh.trade_day[r] + 3) // 7)] for r in rows],
            "tick_by_source": {str(sid): 0.01},
        }

    val_panel = points(val, 1)
    train_panel = points(shard, 0)
    monkeypatch.setattr(evaluation, "panel", lambda: val_panel)
    monkeypatch.setattr(
        evaluation, "snapshot", lambda: {"files": [{"product": "ag"}] * 2}
    )
    stats = blank_stats()

    def net(arm, seed, stats, device):
        m = small(arm)
        return m, training.make_optimizer(m)

    monkeypatch.setattr(train, "network", net)
    monkeypatch.setitem(train.CFG, "steps", 2)
    monkeypatch.setitem(train.CFG, "save_every", 1)
    monkeypatch.setattr(train, "TARGETS", {"ticks": {"0": 0.01}})
    original = train.draw_step

    def draw(*args, **kwargs):
        return original(*args, count=3)

    monkeypatch.setattr(train, "draw_step", draw)
    clean = tmp_path / "standalone-experiment"
    (clean / "configs").mkdir(parents=True)
    (clean / "configs" / "fit_monitor.json").write_text(json.dumps(train_panel))
    (clean / "release.json").write_text(
        json.dumps(
            {
                "files": {
                    "configs/fit_monitor.json": digest(
                        clean / "configs/fit_monitor.json"
                    )
                }
            }
        )
    )
    monkeypatch.setattr(assets, "ROOT", clean)
    monkeypatch.setattr(train, "ROOT", clean)
    release = assets.release_id(False)
    proof = {
        "micro": 2,
        "environment": {"synthetic": True},
        "step_exposures": [draw(corpus, stats, 42, step)[1] for step in (1, 2)],
    }
    _, arr = evaluation.evaluate(small("dense"), corpus, stats, train.CFG, CPU)
    monkeypatch.setitem(train.REF, "panel_sha256", train.panel_fingerprint(arr))
    real_update = train.update

    def interrupted(model, opt, items, st, step, *args):
        if step == 2:
            raise KeyboardInterrupt
        return real_update(model, opt, items, st, step, *args)

    monkeypatch.setattr(train, "update", interrupted)
    import pytest

    kwargs = (
        folder,
        "dense",
        42,
        release,
        proof,
        corpus,
        stats,
        training.device_stats(
            stats, {"turn_class_weights": [1] * 3, "price_scale": 0.005}, CPU
        ),
        CPU,
    )
    with pytest.raises(KeyboardInterrupt):
        train.train_arm(*kwargs)
    assert read_json(folder / "checkpoints.json")["last"]["step"] == 1
    monkeypatch.setattr(train, "update", real_update)
    done = train.train_arm(*kwargs)
    assert done["steps"] == 2 and train.train_arm(*kwargs) == done
    receipt = assets.stage_export(folder, tmp_path / "downloads", "complete.json")
    restored = assets.restore_package(receipt["file"], tmp_path / "recovered")
    monkeypatch.setattr(assets, "ROOT", restored / "experiment")
    train.replay(restored / "run", corpus, stats, CPU)
    with np.load(restored / "run" / "endpoint-evidence.npz") as evidence:
        assert evidence["price"].shape == (4, 64, 4) and evidence["state"].shape == (
            4,
            768,
        )
