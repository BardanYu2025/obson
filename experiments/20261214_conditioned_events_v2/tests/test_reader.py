import itertools
import json
import numpy as np
import torch
import pytest
from src.probe import Reader, bridge, margin, panel, parsed, fit
from src.layout import Anchored
from src.model import Memory
from src.evaluation import (
    events,
    collect,
    credit,
    winners,
    score,
    joint,
    evaluate,
    decide,
)
from src.run import fingerprint


def dummy():
    torch.manual_seed(449)
    return Anchored(Memory("split", 64).eval().requires_grad_(False), True)


def test_price_coordinate():
    d = torch.arange(511).float().reshape(1, -1) / 311
    y = 102 + d.cumsum(1)
    r = y - 102 - (y[:, -1] - 102) * torch.arange(1, 512) / 511
    torch.testing.assert_close(bridge(d), r, atol=5e-5, rtol=1e-5)
    assert torch.allclose(margin(d, -1, 0.2), margin(-d, 1, 0.2))
    assert torch.allclose(bridge(torch.ones_like(d)), torch.zeros_like(d))


def test_boundary_and_no_decoder():
    c = dummy()
    x = torch.randn(504, 511)
    z = c.encode(x, torch.arange(504))
    c.net.reconstruct = lambda *unused: pytest.fail("decode leak")
    fields, pos, coarse = features = parsed(c, z)
    assert fields.shape == (504, 63, 6) and z.shape == (504, 192)
    torch.testing.assert_close(
        bridge(coarse).gather(1, pos[:, 7::8]),
        bridge(x).gather(1, pos[:, 7::8]),
        atol=2e-5,
        rtol=1e-4,
    )
    y = Reader()(features, torch.ones(504, 1), 0.08)
    assert y.shape == (504, 510)
    assert torch.equal(y, margin(coarse, 1.0, 0.08)[:, :510])


def test_events():
    m = np.zeros((4, 510), bool)
    m[0, :4] = m[0, -4:] = True
    m[1, :] = True
    m[2, -1] = True
    f = events(m)
    assert f["duration"].tolist() == [4, 510, 1, 0]
    assert f["visits"].tolist() == [2, 1, 1, 0]
    assert f["timing"].tolist() == [0, 0, -1, 0]
    assert f["start"].tolist() == [0, 0, 509, 0]
    assert f["end"].tolist() == [4, 510, 510, 0]
    assert np.all(
        winners(np.array([[1, 2, 3, 4, 5, 6, 10, 16, 7]]))
        == np.array([[0, 0, 0, 0, 0, 1, 0, 0]])
    )
    assert (
        credit(
            np.ones((1, 8), bool), winners(np.array([[1, 1, 8, 9, 12, 4, 3, 0, 1]]))
        )[0]
        == 0.25
    )


def test_same_tie_breaking():
    g = np.random.default_rng(440)
    a, b = (g.random((100, 5)) < 0.5 for _ in range(2))
    a[:, 0] = True
    b[:, 1] = True
    x = np.zeros_like(a)
    x[:, :2] = True
    y = np.zeros_like(a)
    y[:, 2:] = True
    mean = []
    for order in itertools.permutations(range(5)):

        def chosen(p, t):
            return t[:, order][np.arange(len(p)), np.argmax(p[:, order], axis=1)]

        mean.append(chosen(a, x) & chosen(b, y))
    np.testing.assert_allclose(joint(a, b, x, y), np.mean(mean, axis=0))
    assert (joint(a, a, x, y) == 0).all()
    assert np.isnan(joint(a, b, x, x)).all()


def test_training_and_scoring():
    torch.set_num_threads(2)
    c = dummy()
    ref = fingerprint(c.net)
    cfg = dict(
        init=510,
        seed=515,
        batch=4,
        updates=6,
        lr=0.003,
        threshold=[0.15, 0.4],
        clip=1.0,
    )
    head, opt, trace = fit(c, cfg)
    assert trace == fit(c, cfg)[2]
    assert len(opt["state"]) == 6 and head.local[-1].weight.abs().sum() > 0
    assert fingerprint(c.net) == ref and all(p.grad is None for p in c.net.parameters())
    data = panel("bag", 3119, 48)
    assert np.diff(data["start"].ravel()).min() > 512
    assert np.array_equal(np.sort(data["x"][:, 0]), np.sort(data["x"][:, 7]))
    a = collect(c, head, data, 0.07, True)
    b = collect(c, head, data, 0.3, False)
    assert np.array_equal(a["state"], b["state"])
    assert not np.array_equal(a["reader_up"], b["reader_up"])
    ranks, stats = score(a, b)
    assert stats["truth"]["iou"] == 1 and stats["truth"]["onset_f1"] == 1
    assert np.array_equal(
        ranks["cosine"]["up_duration"], ranks["cosine"]["down_visits"]
    )
    config = dict(
        n=48,
        boot=10,
        boot_seed=839,
        limits=dict(
            min_groups=400,
            top_lift=0.1,
            switch_lift=0.1,
            iou=0.75,
            onset_f1=0.55,
            phase_cost=0.03,
            advantage=0.02,
        ),
    )
    j = evaluate(a, b, config)
    assert json.loads(json.dumps(j, allow_nan=False)) == j
    assert j["methods"]["truth"]["side"] == j["methods"]["truth"]["question"] == 1
    assert j["methods"]["cosine"]["question"] == j["methods"]["cosine"]["side"] == 0
    assert not decide(dict(test=dict(panels=dict(f=dict(novel=j)))))["reusable"]


def test_separate_paths():
    c = dummy()
    head = Reader()
    data = panel("held", 421, 9)
    orig = collect(c, head, data, 0.2, True)
    data["x"][:, 8] *= -1
    alt = collect(c, head, data, 0.2, True)
    for k in orig:
        if not k.startswith("shifted"):
            assert np.array_equal(orig[k][:, :8], alt[k][:, :8])
