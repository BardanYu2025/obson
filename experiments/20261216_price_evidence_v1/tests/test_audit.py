import numpy as np
import torch
import pytest
from src import market, simulation, codec, panel
from src.run import decide
from src.search import P

torch.set_num_threads(1)


def fake(n=64, t=512):
    return codec.synthetic(n, t, torch.Generator().manual_seed(71)).long().numpy()


def test_query_and_boundary():
    x = np.full((4, 8, 4), 100)
    x[:, :3, 1] = 102
    x[:, 3, 1] = 102
    x[1:, 4, 1] = 105
    x[2, 4, 3] = 104
    x[3, 6] = 104
    start = np.zeros(4, dtype=int)
    y = np.array([[0, 5, 5], [1, 1, 5], [2, 1, 1], [3, 1, 3]])
    assert np.array_equal(panel.question(x, start, 1, 3, 5), y)
    assert np.array_equal(panel.question(-x[:, :, [0, 2, 1, 3]], start, -1, 3, 5), y)
    assert panel.score(y, y, np.array([1, 2, 1, 2]))["macro"] == 1
    assert np.array_equal(
        panel.question(panel.canonical(x * 100 + 25), start, 1, 3, 5), y
    )
    with pytest.raises(ValueError):
        panel.question(x, start + 1, 1, 3, 5)


def test_hard_alphabet():
    f = codec.Memory()
    a = torch.from_numpy(fake(8, 65)).float()
    raw, z = f.encode(a)
    assert torch.equal(z, codec.unpack(raw))
    assert np.array_equal(raw.numpy(), panel.anchor_code(a.numpy().astype("i8")))
    z = codec.unpack(torch.arange(252).byte())
    assert len(torch.unique(z, dim=0)) == 252
    with pytest.raises(ValueError):
        codec.unpack(torch.tensor([252], dtype=torch.uint8))
    with torch.no_grad():
        f.write.out.weight.fill_(2)
    b, v = f.encode(a)
    assert torch.equal(b // 28, raw // 28)
    assert torch.equal(codec.unpack(b), v)
    assert torch.equal(f.observation(a, 2, 57), f.observation(a + 4, 2, 57))


def test_no_leak_and_expiry():
    assert simulation.probe()["old_rows_rewritten_max"] <= 3
    # Grid changes need recanonicalization, never cache stale rows.
    x = fake(1, 513) * 4
    x[0, 0, 1] += 1
    assert not np.array_equal(
        panel.canonical(x[:, :512])[:, 1:], panel.canonical(x[:, 1:])[:, :511]
    )
    v = x.copy()
    v[:, 0] += 900
    assert np.array_equal(panel.canonical(x[:, 1:]), panel.canonical(v[:, 1:]))


def test_matched_and_visible(monkeypatch):
    monkeypatch.setitem(P, "screen_steps", 2)
    result = simulation.run()
    assert len(result["trials"]) == 8
    for t in result["trials"]:
        assert min(t["audits"][0]["writer_norms"]) > 0
        assert len(t["first16"]) == 5 and t["params"] > 0
    s = {
        "counts": [200] * 4,
        "known_rule": {"delta": {"macro": 0.95}},
        "example_only": {
            "eligible": True,
            "scores": {"anchor": {"auc": 0.61, "count": [10] * 27, "cells": 270}},
        },
    }
    m = {
        "development1": dict(products=30, blocks=27, sides={"1": s, "-1": s}),
        "protected": {"h": dict(protected=100, count=100)},
    }
    assert decide(m, result)["checks"]["coverage1"]
    s["counts"][0] = 2
    assert decide(m, result)["decision"] == "stop"
    import json

    json.dumps([result, decide(m, result)], allow_nan=False)


def test_ranking_same_inputs(tmp_path, monkeypatch):
    monkeypatch.setitem(P, "per_class", 1)
    monkeypatch.setitem(P, "repeats", 2)
    q = fake(80, 512)
    group = np.repeat(["a", "b"], 40)
    buf = (
        q,
        dict(a=q[:, 0]),
        group,
        np.zeros(80, int),
        np.arange(80),
        np.full(80, 5, int),
    )
    y = np.tile([1, -1], 40)
    a = {"anchor": np.stack([y, 2 * y], 1)}
    r = market.retrieval(a, a, buf, buf, y, y, 10)
    assert r["scores"]["anchor"]["auc"] == 1
    _, ref = market.field_panel(buf, tmp_path, "calibration1")
    data, _ = market.field_panel(buf, tmp_path, "development1", ref)
    assert data["n"] == 80
    for side in data["sides"].values():
        if min(side["counts"]) > 0:
            assert side["known_rule"]["raw"]["macro"] == 1
    import json

    json.dumps(data, allow_nan=False)


def test_values_and_precision():
    a = fake(1, 512)
    a[:, 0, 1] = 0
    with pytest.raises(ValueError):
        panel.canonical(a)
    x = np.full((2, 512, 4), 100, dtype="i8")
    for v in panel.fixed_views(x).values():
        assert np.all(panel.question(v, np.array([0, 406]), 1, 47, 59)[:, 0] == 0)
    x = fake(2, 512)
    assert np.array_equal(panel.facts(x), codec.transform(torch.from_numpy(x)).numpy())
    y = market.relation_profile(x[:, :106, 1:], 47)
    assert y.shape == (2, 32) and np.isfinite(y).all()


def test_identical_counterfactual():
    q = np.ones((1, 512, 4), dtype=np.int64) * 100
    q[:, 0, 1] = 102
    q[:, 47, 1] = 103
    q[:, 48] = 104
    y = panel.question(q, np.array([0]), 1, 47, 59)
    # A change of grid can distinguish the charts. Keep this negative case.
    assert market.witnesses(q, np.array([0]), 1, y)["pairs"] == 0
    q[:, 20, 2] = 99
    w = market.witnesses(q, np.array([0]), 1, y)
    assert w["pairs"] == w["class_changed"] == 1
