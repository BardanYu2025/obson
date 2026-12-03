import copy
import gzip
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

from src import assets, evaluate as evaluation, scoring, train
from src.common import digest, read_json
from src.dataset import Corpus, make_shard
from src.model import _read_plan
from src.path_loss import component_loss
from src.views import U, blank_stats, sample
from synthetic_market import small, market

CPU = torch.device("cpu")
torch.set_num_threads(1)


def test_normal_read_shapes_hidden_inputs_and_addresses(corpus):
    stats = blank_stats()
    m, _ = train.attach(small("P3", stats), 42, CPU, "gated")
    sh = corpus.shard(0)
    ordinary = sample(sh, 290, stats)
    masked = sample(sh, 290, stats, (278, 255))
    for s in (ordinary, masked):
        z = m.encode(s)
        idx = np.flatnonzero((s.period == 0) & (s.age > 0) & (s.age <= 64))
        q = (s.query, s.period, s.current, s.block, s.slot)
        post, pre, _ = m.read(z, *q, idx)
        chosen = np.array([31, 4, 5, 31, 20, 1])
        again = m.read(z, *q, idx[chosen])[0]
        torch.testing.assert_close(again, post[chosen], rtol=1e-5, atol=2e-6)
        valid = s.facts[:4, 4][::-1].astype(bool)
        observed = post[:, 0].detach().numpy().reshape(4, 16) @ U
        np.testing.assert_allclose(
            observed[valid], s.facts[:4, :2][::-1][valid], atol=1e-8
        )
        if s is masked:
            assert not valid.all()
        d = m.history.detail
        addr = torch.tensor(s.query[idx]).reshape(4, 16, 10)
        st = m.condition(z).expand(4, -1)
        residual = d(st, addr, m.basis, torch.tensor(valid.copy())) / d.scale
        level = d.level(d.features(st, addr)).double()
        torch.testing.assert_close(residual.mean(-1, keepdim=True), level)
        assert np.allclose((residual @ m.basis).detach().numpy()[valid], 0.0, atol=1e-9)
    other = SimpleNamespace(
        time=sh.time,
        flags=sh.flags,
        trade_day=sh.trade_day,
        segment=sh.segment,
        bars=[b.copy() for b in sh.bars],
    )
    for bars in other.bars:
        bars["v"][bars["b"] > 290, :4] *= 1.09
    assert torch.equal(m.encode(ordinary), m.encode(sample(other, 290, stats)))
    partial = _read_plan(
        np.zeros(12, dtype=int), np.arange(4, 16), [2], np.zeros(32, bool), True
    )
    assert partial.expanded.tolist() == [2] and not len(partial.detail_groups)


def test_direction_loss_breaks_on_recess_or_missing_slots():
    prices = np.full((4, 4), 100.0)
    geo = np.zeros((4, 5))
    geo[:, 3] = [0, 15, 31, 32]
    s = SimpleNamespace(block=np.zeros(4), geom=geo, physical=prices, anchor=100.0)
    ix = np.array([0, 1, 2])
    output = torch.zeros((3, 7), dtype=torch.float64, requires_grad=True)
    assert component_loss(output, s, ix, torch.ones(6)).item() == 0.0
    changed = output.detach().clone().requires_grad_()
    loss = component_loss(changed, s, np.array([1, 2, 3]), torch.ones(6))
    assert loss.item() > 0
    # Raising the third predicted close penalizes a genuinely flat connected pair.
    rising = changed.detach().clone()
    rising[-1, 0] = 2
    assert component_loss(rising, s, np.array([1, 2, 3]), torch.ones(6)) > loss


def test_seams_never_credited_as_interior_and_guards_can_veto():
    t = np.arange(64)[None, :]
    c = np.tile([1.0, 2.0], 32)[None, :, None].repeat(4, axis=-1)
    p = c.copy()
    stats = scoring.block_metrics(p, c, t, np.array([1]))
    assert (stats["interior"]["hits"], stats["seam"]["hits"]) == (56, 6)
    t[:, 16:] += 2
    after = scoring.block_metrics(p, c, t, np.array([1]))
    assert after["interior"]["hits"] == 56 and after["seam"]["hits"] == 4
    true_weeks = {str(i): [100, 10] for i in range(11)}
    p = dict(
        windows=512,
        turns=1200,
        flat_count=5,
        up=90,
        down=90,
        flat_false=0.0,
        price_mae=[0.1] * 4,
        price_over_flat=[0.4] * 4,
        span_fraction=0.9,
        correlation=0.91,
        direction=0.66,
        interior=dict(turns=1100, hits=110, called=200, false=90, weekly=true_weeks),
        seam=dict(turns=100, hits=12, called=18, false=6, weekly={"0": [100, 12]}),
        level_rmse_bp=8.0,
    )
    parent = dict(post=p, guards={"R": 1.0}, guard_support="match")
    fixed = copy.deepcopy(parent)
    fixed["post"]["level_rmse_bp"] = 7.0
    gated = copy.deepcopy(fixed)
    k = gated["post"]["interior"]
    k.update(hits=176, called=266, weekly={str(i): [100, 16] for i in range(11)})
    gated["static_gate_post"] = copy.deepcopy(fixed["post"])
    good = scoring.judgement(fixed, gated, parent, train.DESIGN)
    assert good["fixed_pass"] and good["gated_pass"]
    constant = copy.deepcopy(gated)
    constant["static_gate_post"] = copy.deepcopy(gated["post"])
    assert not scoring.judgement(fixed, constant, parent, train.DESIGN)["gated_pass"]
    for key, value in [("R", 1.11), ("R", 1.0)]:
        gated["guards"][key] = value
        if value == 1.0:
            gated["post"]["seam"]["false"] += 6
        assert not scoring.judgement(fixed, gated, parent, train.DESIGN)["gated_pass"]
    mixed = {"P3-42": good, "P3-43": dict(good, gated_pass=False)}
    assert scoring.verdict(mixed, train.DESIGN)["decision"] == "fixed"


def test_full_matrix_packages_resume_and_prices(tmp_path, monkeypatch):
    stats = blank_stats()
    times, raw = market()
    raw[1::6, 3] = raw[:-1:6, 3]
    raw[1:, 0] = raw[:-1, 3]
    raw[:, 1] = np.maximum(raw[:, 0], raw[:, 3]) + 0.02
    raw[:, 2] = np.minimum(raw[:, 0], raw[:, 3]) - 0.02
    cache = tmp_path / "cache"
    cache.mkdir()
    groups = []
    for i, shift in enumerate([0, 126 * 1440]):
        t = times + shift
        g, _ = make_shard(
            cache / f"s{i:04d}",
            {"id": i, "product": "ag", "symbol": "SHFE.ag2312", "contract": "ag2312"},
            t,
            raw,
            t,
            np.unique(t // 1440),
            np.ones_like(np.unique(t // 1440)),
        )
        groups.extend(g)
    (cache / "catalogue.json").write_text(json.dumps({"groups": groups}))
    ds = Corpus(cache)
    sh = ds.shard(1)
    rows = [[1, e, int((sh.trade_day[e] + 3) // 7)] for e in (270, 290, 310)]
    root = tmp_path / "sealed"
    (root / "configs").mkdir(parents=True)
    (root / "release.json").write_text('{"files":{}}')
    (root / "configs/panels.json.gz").write_bytes(
        gzip.compress(
            json.dumps(
                {
                    "decision": rows,
                    "fit": [
                        [0, e, int((ds.shard(0).trade_day[e] + 3) // 7)]
                        for _, e, _ in rows
                    ],
                    "tick_by_source": {"1": 0.01},
                }
            ).encode()
        )
    )
    support = dict(windows=3, turns=0, up=0, down=0, flat_count=0, interior=0, seam=0)
    for _, e, _ in rows:
        d = np.sign(np.diff(sh.bars[0]["v"][e - 64 : e, 3]))
        turn = d[:-1] * d[1:] < 0
        inner = (np.arange(62) % 16) < 14
        for k, x in [
            ("turns", turn),
            ("up", d > 0),
            ("down", d < 0),
            ("flat_count", d == 0),
            ("interior", inner & turn),
            ("seam", ~inner & turn),
        ]:
            support[k] += int(x.sum())
    design = dict(
        train.DESIGN,
        steps=2,
        save_every=1,
        guard_n=3,
        reference_fit_n=3,
        expected_support=support,
        interior_turns_by_week={str(rows[0][2]): support["interior"]},
    )
    monkeypatch.setattr(train, "DESIGN", design)
    for mod in (train, assets, evaluation):
        monkeypatch.setattr(mod, "ROOT", root)
    release = dict(release_sha256="test", commit="test")
    monkeypatch.setattr(train, "release_id", lambda published=True: release)
    monkeypatch.setattr(train, "device_setup", lambda: CPU)
    monkeypatch.setattr(train, "prepare_data", lambda *args: (ds, stats))
    monkeypatch.setattr(train, "source_path", lambda *args: tmp_path / "unused")
    monkeypatch.setattr(
        train,
        "frozen_parent",
        lambda name, path, pin, stats, device: small("P3", stats, int(name[-2:])),
    )
    monkeypatch.setattr(train, "StateModel", lambda arm, stats: small(arm, stats))
    monkeypatch.setattr(train, "source_probe", lambda *args: None)
    monkeypatch.setattr(
        train,
        "launch_replay",
        lambda restored, cache, raw: train.replay(restored / "run", ds, stats, CPU),
    )
    old = train.step_once
    monkeypatch.setattr(train, "step_once", lambda *args: old(*args, quotas=(2, 1, 1)))
    baseline = {
        k: evaluation.evaluate(small("P3", stats, int(k[-2:])), ds, stats, design)[
            "post"
        ]
        for k in design["sources"]
    }
    monkeypatch.setattr(train, "REFERENCE", {"scores": baseline})
    work = tmp_path / "work"
    download = tmp_path / "download"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "matrix",
            "--work",
            str(work),
            "--download",
            str(download),
            "--cache",
            str(cache),
        ],
    )
    train.main()
    result = read_json(download / "expert-decision.json")
    assert len(list(download.glob("*.tar.gz"))) == 4
    assert result["prices"]["sha256"] == digest(download / "expert-prices.npz")
    with np.load(download / "expert-prices.npz") as f:
        assert f["truth"].shape == (3, 64, 4) and f["P3-42-fixed-gate"].shape == (3, 4)
        assert f["P3-42-static-gate"].shape == f["truth"].shape
        assert np.all(f["P3-42-fixed-gate"] == 0.5) and np.any(
            f["P3-42-gated-gate"] != 0.5
        )
    restored = tmp_path / "restore"
    assets.restore_package(next(download.glob("P3-42-gated-*.tar.gz")), restored)
    train.replay(restored / "run", ds, stats, CPU)
    train.main()
    assert result == read_json(download / "expert-decision.json")
    assert len(list(download.glob("*.tar.gz"))) == 4
