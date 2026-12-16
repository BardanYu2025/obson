import numpy as np
import torch
import pytest
from src import market, measure, toy
from src.candles import random_path


def synthetic():
    return random_path(torch.Generator().manual_seed(71), 4, 513)


def test_lattice():
    x = np.array([[500, 507, 521, 507, 521, 500], [1] * 6, [0, 100, 300, 900, 901, 3]])
    chart, exact = measure.byte_chart(x)
    assert chart.dtype == np.uint8 and exact.tolist() == [True, True, False]
    np.testing.assert_array_equal(measure.facts(chart[:2]), measure.facts(x[:2]))
    assert chart[1].max() == 0


def test_order_ties():
    x = np.array([[1, 3, 2, 3, 1], [5, 3, 1, 1, 5]])
    assert measure.facts(x).tolist() == [[1, 2, -1], [1, 2, 1]]


def test_delta_partition():
    q = synthetic().numpy()[:, :, 3]

    def count(c, r):
        return sum(
            bool((i == 0 or c[i - 1] <= r) and min(c[i : i + 3]) > r)
            for i in range(len(c) - 2)
        )

    y = np.array([count(c[1:-2], c[-1]) - count(c[1:-2], c[-2]) for c in q])
    summary = market.audit_edges(q, y, y)
    assert summary["all_error"] == 0
    with pytest.raises(AssertionError):
        market.audit_edges(q, y + 1, y)


def test_interval_values():
    x = synthetic()[:, 1:]
    y = toy.segments(x)
    assert y.shape == (4, 8, 128, 4)
    for j, t in enumerate(toy.P["starts"]):
        assert torch.equal(y[:, j], x[:, t : t + 128])
    model = toy.create(42)
    u = model.encode(y)
    assert u.shape == (4, 8, 32)
    q = x.clone()
    q[:, 0] += 8
    assert torch.equal(model.encode(toy.segments(q))[:, 1:], u[:, 1:])
    assert torch.isfinite(model.encode(torch.ones_like(y))).all()


def test_no_hidden_prices():
    q = toy.segments(synthetic()[:, :512])
    mask = torch.arange(128).remainder(4).lt(2).expand_as(q[..., 0])
    model = toy.create(43)
    alt = q.clone()
    alt[~mask] += 1000
    assert torch.equal(model.encode(q, mask), model.encode(alt, mask))


def test_same_distribution_different_paths():
    c = torch.arange(128).float()[None, None]
    d = c.clone()
    d[:, :, 1::2] = d[:, :, 1::2].flip(-1)
    assert torch.equal(toy.profiles(c, False), toy.profiles(d, False))
    assert not torch.equal(toy.profiles(c, True), toy.profiles(d, True))
    assert torch.equal(toy.profiles(c, True), toy.profiles(c.flip(-1), True))


def test_target_only():
    q = synthetic()
    models = [toy.create(43) for _ in range(2)]
    assert toy.digest(models[0]) == toy.digest(models[1])
    a = []
    for arm, m in zip(toy.P["arms"], models, strict=True):
        loss, parts = toy.losses(m, q, 0, arm)
        loss.backward()
        assert all(
            v.grad is not None and v.grad.isfinite().all() for v in m.parameters()
        )
        a.append(parts.detach())
    assert torch.equal(a[0][[0, 2, 3]], a[1][[0, 2, 3]]) and a[0][1] != a[1][1]


def test_span_identity_all_cuts():
    x = np.array([0, 2, 2, 2, 2, 0, 2, 2, 0, 2, 2, 2, 1, 1])

    def covers(k):
        return sum(min(x[j : j + k]) > 1 for j in range(len(x) - k + 1))

    assert covers(1) - covers(2) == 3 and covers(3) - covers(4) == 2
    assert max(k for k in range(1, len(x) + 1) if covers(k)) == 4


def test_scoring():
    c = np.random.default_rng(75).normal(size=(256, 512)).cumsum(1)
    target = measure.questions(c, 97)
    assert target.shape == (256, 4, 3)
    scores = measure.assess(target, target)
    assert (
        scores["duration"]["oldest_latest"] == scores["entries"]["oldest_latest"] == 1
    )
    assert scores["order"]["balanced"] == 1
    f = measure.pairmean(c)
    assert f.shape == (256, 256) and f.dtype == np.float16
    y = measure.ridge(f[:200], target[:200], f[200:])
    assert y.shape == (56, 4, 3)
