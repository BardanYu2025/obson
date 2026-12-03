import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import train, evaluate as evaluation, assets
from src.adjacent import chain_prices, coordinates, restore_ohlc, chain_forward
from src.common import read_json, digest
from src.dataset import make_shard, Corpus
from src.objective import optimizer, update
from src.views import blank_stats, sample
from synthetic_market import small, market

torch.set_num_threads(1)
CPU = torch.device("cpu")


def test_four_coordinates_and_boundaries(corpus):
    prices = np.array(
        [[80, 101, 79, 100], [101, 109, 90, 93], [92, 100, 91, 100]], float
    )
    np.testing.assert_allclose(
        restore_ohlc(prices[:-1, 3], coordinates(prices)), prices[1:], atol=1e-12
    )
    sh = corpus.shard(0)
    end = 123
    assert chain_prices(sh, end, 0) is not None
    assert chain_prices(sh, end, 1) is None and chain_prices(sh, 2, 0) is None
    for bad in ("link", "missing", "recess", "roll", "split", "warmup"):
        clone = SimpleNamespace(
            time=sh.time.copy(),
            flags=sh.flags.copy(),
            segment=sh.segment.copy(),
            bars=[sh.bars[0].copy()],
        )
        if bad == "link":
            clone.bars[0]["link"][end - 2] = False
        if bad == "missing":
            clone.bars[0]["v"][end - 2, 3] = np.nan
        if bad == "recess":
            clone.time[end - 1 :] += 15
        if bad == "roll":
            clone.segment[end - 1 :] += 1
        if bad == "split":
            clone.flags[end - 1, 0] = 1
        if bad == "warmup":
            clone.flags[end - 2, 1] = 0
        assert chain_prices(clone, end, 0) is None


@pytest.mark.parametrize("arm", ["P2", "P3"])
def test_only_encoder_gradient_switch_and_optimizer_resume(
    arm, corpus, monkeypatch, tmp_path
):
    stats = blank_stats()
    monkeypatch.setattr(train, "CHAINS", dict(train.CHAINS, fit=[[0, 287], [0, 305]]))
    order = np.array([[0, 1], [1, 0]])
    path_scale, local_scale = train.scales(CPU)
    baseline = small(arm, stats)
    opt = optimizer(baseline)
    update(
        baseline,
        opt,
        corpus,
        stats,
        42 + train.DESIGN["fit_rng_offset"],
        1,
        train.DESIGN["steps"],
        quotas=(2, 1, 1),
        microbatch=train.DESIGN["base_micro"],
        path_scales=path_scale,
        peak_lr=train.DESIGN["peak_lr"],
    )
    results = []
    for mode in train.MODES:
        m, op = train.attach(small(arm, stats), 42, CPU)
        assert m.delta_head.net[0].in_features == m.encoder.terminal.numel() - (
            160 if arm == "P3" else 0
        )
        x, h = train.step_once(
            m,
            op,
            corpus,
            stats,
            42,
            mode,
            1,
            order,
            path_scale,
            local_scale,
            True,
            (2, 1, 1),
        )
        if mode == "control":
            for k in baseline.state_dict():
                assert torch.equal(baseline.state_dict()[k], m.state_dict()[k])
        results.append(
            (
                h,
                train.fingerprint(m.encoder),
                train.fingerprint(m.delta_head),
                train.fingerprint(m.history),
                train.fingerprint(m.describe),
            )
        )
        assets.save_checkpoint(tmp_path / mode, m, op, 1, [x["aux_loss"]], mode)
        restored, op2 = train.attach(small(arm, stats), 42, CPU)
        assets.load_checkpoint(tmp_path / mode, "last", restored, op2, mode)
        for net, optim in ((m, op), (restored, op2)):
            train.step_once(
                net,
                optim,
                corpus,
                stats,
                42,
                mode,
                2,
                order,
                path_scale,
                local_scale,
                False,
                (2, 1, 1),
            )
        assert train.fingerprint(m) == train.fingerprint(restored)
    a, b = results
    assert a[0] == b[0] and a[1] != b[1] and a[2:] == b[2:]


def test_causal_prefix_and_no_fixed_fact_input(corpus, monkeypatch):
    stats = blank_stats()
    model, _ = train.attach(small("P3", stats), 42, CPU)
    scale = train.scales(CPU)[1]
    sh = corpus.shard(0)
    end = 260
    z0 = model.encode(sample(sh, end - 1, stats)).detach()
    clone = SimpleNamespace(
        time=sh.time,
        flags=sh.flags,
        segment=sh.segment,
        trade_day=sh.trade_day,
        bars=[b.copy() for b in sh.bars],
    )
    for bars in clone.bars:
        bars["v"][bars["b"] >= end, :4] *= 1.01
    assert torch.equal(z0, model.encode(sample(clone, end - 1, stats)).detach())
    loss, y, _ = chain_forward(model, corpus, stats, (0, end), 0, scale, True)
    orig = model.encode

    def replace_fixed(history):
        z = orig(history)
        return torch.cat(
            (z[:, :160] + torch.arange(len(z))[:, None] * 1000, z[:, 160:]), 1
        )

    monkeypatch.setattr(model, "encode", replace_fixed)
    loss2, y2, _ = chain_forward(model, corpus, stats, (0, end), 0, scale, True)
    assert torch.equal(loss, loss2) and torch.equal(y, y2) and (y[:, 0] == 0).all()


def test_far_ages_and_guard_can_veto():
    actual = np.tile([1.0, 2.0, 1.0, 3.0], 16)[None, :, None].repeat(4, axis=-1)
    wall = np.arange(64)[None, :]
    near = actual.copy()
    near[:, :32] = 1
    far = evaluation.turns_in_band(near, actual, wall, 0, 32)
    assert far["hits"] == 0 and far["turns"] == 30
    base = dict(
        windows=512,
        turns=1000,
        up=1000,
        down=1000,
        flat_count=10,
        turn_recall=0.1,
        precision=0.3,
        false_per_true=0.1,
        flat_false=0.01,
        price_mae=[0.1] * 4,
        price_over_flat=[0.2] * 4,
        span_fraction=0.8,
        correlation=0.9,
        direction=0.7,
        weeks={str(w): [100, 10] for w in range(10)},
        ages={"33_64": {"turns": 500, "recall": 0.1}},
    )
    ctrl = {"post": base, "guard_support": "same", "guards": {"R": 1.0}}
    better = dict(base, turn_recall=0.16, weeks={str(w): [100, 16] for w in range(10)})
    aux = dict(ctrl, post=better)
    assert not evaluation.judgement(ctrl, aux, base, train.DESIGN)["effective"]
    better["ages"] = {"33_64": {"turns": 500, "recall": 0.14}}
    assert evaluation.judgement(ctrl, aux, base, train.DESIGN)["effective"]
    aux["guards"] = {"R": 1.11}
    assert not evaluation.judgement(ctrl, aux, base, train.DESIGN)["effective"]


def test_final_one_state_prices_full_package_and_replay(tmp_path, monkeypatch):
    stats = blank_stats()
    folder = tmp_path / "data"
    folder.mkdir()
    t, raw = market()
    # Introduce genuine flat closes without creating source-padded OHLC.
    raw[1::6, 3] = raw[:-1:6, 3]
    raw[1:, 0] = raw[:-1, 3]
    raw[:, 1] = np.maximum(raw[:, 0], raw[:, 3]) + 0.02
    raw[:, 2] = np.minimum(raw[:, 0], raw[:, 3]) - 0.02
    all_groups = []
    for sid, month in enumerate([0, 126 * 1440]):
        clock = t + month
        g, _ = make_shard(
            folder / f"s{sid:04d}",
            {"id": sid, "product": "ag", "symbol": "SHFE.ag2312", "contract": "ag2312"},
            clock,
            raw,
            clock,
            np.unique(clock // 1440),
            np.ones_like(np.unique(clock // 1440)),
        )
        all_groups.extend(g)
    (folder / "catalogue.json").write_text(json.dumps({"groups": all_groups}))
    ds = Corpus(folder)
    root = tmp_path / "sealed"
    (root / "configs").mkdir(parents=True)
    release = {"release_sha256": "synthetic", "commit": "synthetic"}
    (root / "release.json").write_text('{"files":{}}')
    monkeypatch.setattr(assets, "ROOT", root)
    monkeypatch.setattr(evaluation, "ROOT", root)
    rows = [[1, e, int((ds.shard(1).trade_day[e] + 3) // 7)] for e in [270, 290, 310]]
    (root / "configs/panels.json.gz").write_bytes(
        gzip.compress(
            json.dumps({"decision": rows, "tick_by_source": {"1": 0.01}}).encode()
        )
    )
    support = {
        "windows": len(rows),
        "turns": 0,
        "far_turns": 0,
        "up": 0,
        "down": 0,
        "flat_count": 0,
    }
    for sid, e, _ in rows:
        sh = ds.shard(sid)
        c = sh.bars[0]["v"][e - 64 : e, 3]
        dif = np.diff(c)
        for k, mask in (("up", dif > 0), ("down", dif < 0), ("flat_count", dif == 0)):
            support[k] += int(mask.sum())
        support["turns"] += int((dif[:-1] * dif[1:] < 0).sum())
        support["far_turns"] += int((dif[:30] * dif[1:31] < 0).sum())
    monkeypatch.setattr(
        train,
        "DESIGN",
        dict(train.DESIGN, steps=2, save_every=1, guard_n=4, expected_support=support),
    )
    monkeypatch.setattr(
        train,
        "CHAINS",
        dict(
            train.CHAINS,
            fit=[[0, 280], [0, 290], [0, 300], [0, 310]],
            decision=[[1, 280], [1, 300]],
        ),
    )
    monkeypatch.setattr(
        train, "init", lambda n, path, st, dev: train.attach(small("P3", st), 42, dev)
    )
    monkeypatch.setattr(train, "StateModel", lambda a, st: small(a, st))
    monkeypatch.setattr(train, "release_id", lambda published=False: release)
    monkeypatch.setattr(train, "source_probe", lambda *args: None)
    original = train.step_once

    def short(*args, **kwargs):
        return original(*args, **kwargs, quotas=(2, 1, 1))

    monkeypatch.setattr(train, "step_once", short)
    proof = train.preflight("P3-42", None, ds, stats, tmp_path, CPU)
    download = tmp_path / "download"
    download.mkdir()
    final_folder = tmp_path / "P3-42-delta"
    c = train.run(
        "P3-42", "delta", None, ds, stats, final_folder, download, release, proof, CPU
    )
    assert c["step"] == 2 and train.verify_stage(final_folder) == c
    evidence = np.load(final_folder / "endpoint-evidence.npz")
    assert evidence["state"].shape == (3, 168) and evidence["post"].shape == (3, 64, 4)
    score = read_json(final_folder / "scores.json")
    assert score["local"]["over_previous_close"][0] is None
    archive = next(download.glob("*.tar.gz"))
    restored = tmp_path / "restored"
    assets.restore_package(archive, restored)
    train.replay(restored / "run", ds, stats, CPU)
    assert digest(restored / "run" / "scores.json") == digest(
        final_folder / "scores.json"
    )
