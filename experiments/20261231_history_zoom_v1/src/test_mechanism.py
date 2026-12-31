import itertools
import numpy as np
import torch
from zoom import (
    layout,
    outcomes,
    choose,
    payoff,
    summarize,
    rules,
    conditional_null,
    chance_bound,
)
from sim import make, sample, tensor
from trial import compute, Reader, Screen
from decision import keep


def test_ordered_recurrence_and_variance():
    a = make(1, 8, 166)
    g, b = outcomes(a)
    for i, q in enumerate(a[0, 28:, -1, 3]):
        for j, c in enumerate(a[0, :28, :, 3]):
            s = np.sign(c - q)
            triple = [
                x * y < 0 and y * z < 0 for x, y, z in itertools.combinations(s, 3)
            ]
            assert np.isclose(b[0, i, j], np.mean(triple))
            m = s.reshape(4, 2).mean(1).repeat(2)
            assert np.isclose(g[0, i, j], s.var() - ((s - m) ** 2).mean())


def test_null_exact():
    a = make(1, 8, 55)
    a[:, 28:, -1, 3] = a[0, 0, 3, 3]
    row = conditional_null(a)[0, 0, 0]
    c = a[0, 0, :, 3] - a[0, 28, -1, 3]
    v = [
        np.sign(c[[0, *ids, 7]]).reshape(4, 2).mean(1).var()
        for ids in itertools.permutations(range(1, 7))
    ]
    assert np.isclose(row, np.mean(v))


def test_distinct_gain_same_legal_preview():
    a = np.full((2, 32, 8, 4), 100.0)
    for j, c in enumerate(
        [[99, 99, 99, 99, 101, 101, 101, 101], [99, 101, 99, 101, 99, 101, 99, 101]]
    ):
        a[j, 0, :, 3] = c
        a[j, 0, 1:, 0] = c[:-1]
        a[j, 0, :, 1] = 101
        a[j, 0, :, 2] = 99
    g, b = outcomes(a)
    assert g[0, 0, 0] == 1 and g[1, 0, 0] == 0 and b[0, 0, 0] == 0 and b[1, 0, 0] > 0
    p = layout(a)
    assert np.array_equal(p[0], p[1])
    assert torch.equal(*tensor(p).unbind(0))


def test_payoff_monic():
    a = make(48, 16, 619)
    g, b = outcomes(a)
    d = summarize(g, b, rules(layout(a)))
    assert all((w[:, 0] <= d["best"][:, 0] + 1e-10).all() for w in d.values())
    assert all((w[:, 1] <= d["best_return"][:, 1] + 1e-10).all() for w in d.values())
    c = chance_bound(a)
    assert (c[:, 0] + 1e-12 >= c[:, 1]).all()
    assert (choose(g).sum(2) == 2).all() or np.allclose(choose(g).sum(2), 2)


def test_query_preference_preserved():
    g = outcomes(make(64, 16, 1234), False)
    p = choose(g)
    q = (p.sum(1, keepdims=True) - p) / 3
    np.testing.assert_allclose(p.sum(1), q.sum(1), atol=1e-10)
    assert payoff(p, g).mean() > payoff(q, g).mean()


def test_all_flat_and_ties():
    x = np.ones((2, 32, 16, 4))
    g, b = outcomes(x)
    assert not g.any() and not b.any()
    assert np.allclose(choose(g), 2 / 28)
    assert not conditional_null(x).any()


def test_gradients_and_input_privacy():
    torch.set_num_threads(1)
    torch.manual_seed(814)
    m, r = Screen(), Reader()
    x, g = sample(6, 16, 979)
    scores = []
    for arm in ["P", "J"]:
        m.zero_grad(set_to_none=True)
        r.zero_grad(set_to_none=True)
        a, b, y, z = compute(m, r, x, g, arm)
        b.backward()
        assert any(t.grad is not None for t in r.parameters())
        enc, dec = m.groups()
        assert all(t.grad is None for t in dec)
        assert any(t.grad is not None and t.grad.abs().sum() > 0 for t in enc) == (
            arm == "J"
        )
        scores.append(z.detach())
    assert torch.equal(scores[0], scores[1]) and torch.equal(
        scores[1], compute(m, r, x, g.flip(2), "J")[3]
    )
    assert not keep(
        dict(mae=1, old=1, recent=1, wick=1, p99=1, recall=1, false=0),
        dict(mae=1, old=1.101, recent=1, wick=1, p99=1, recall=1, false=0),
    )


def test_no_id_time_or_quote_shortcut():
    a = make(8, 16, 737)
    b = a * 7
    np.testing.assert_allclose(outcomes(a), outcomes(b))
    assert torch.allclose(tensor(layout(a)), tensor(layout(b)), atol=1.0e-6)
    for k, v in rules(layout(a)).items():
        if k != "range":
            np.testing.assert_allclose(v, rules(layout(b))[k])


def test_stress_certificate():
    from zoom import recoverable

    a = make(32, 16, 87)
    floor = recoverable(a)
    for k in range(4):
        x = a * np.exp(np.random.default_rng(k).uniform(-0.5e-4, 0.5e-4, size=a.shape))
        captured = payoff(choose(outcomes(x, False)), outcomes(a, False))
        assert (captured + 1.0e-7 >= floor).all()
    a[..., 3] = (a[..., 3] - 100000) * 20 + 100000
    for k in range(3):
        x = a * np.exp(np.random.default_rng(k).uniform(-0.5e-4, 0.5e-4, size=a.shape))
        captured = payoff(choose(outcomes(x, False)), outcomes(a, False))
        assert (captured + 1.0e-7 >= recoverable(a)).all()


def test_report_roundtrip():
    import json
    from market import compute as arithmetic, assess

    a = make(128, 16, 212)
    v = arithmetic(a)
    row = assess(np.arange(128) // 4, v["all_scores"], v["stats"])
    assert json.loads(json.dumps(row, allow_nan=False))["precision_floor"] <= 1
