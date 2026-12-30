import numpy as np
import torch
from relation import (
    center,
    edges,
    gram,
    unit,
    source,
    held,
    scores,
    accuracy,
    COUNTS,
    remove_line,
)
from synthetic import candles, universe, build, relation, objective
from screen import null


def test_cancel_and_rank():
    rng = np.random.default_rng(9)
    for n in COUNTS:
        x = rng.normal(size=(4, n, 5))
        g = gram(x)
        row = rng.normal(size=(4, n, 1))
        a = center(g)
        np.testing.assert_allclose(a.sum(-1), 0, atol=1e-12)
        np.testing.assert_allclose(center(a), a, atol=1e-12)
        np.testing.assert_allclose(center(g + row + row.swapaxes(1, 2)), a, atol=1e-12)
        assert edges(g).shape == (4, n * (n - 1) // 2)


def test_same_input_opposite_truth():
    x = next(null())[:2].reshape(-1, 512, 4)
    a, b = x.copy(), x.copy()
    a[:, 1::2] = np.nan
    b[:, 0::2] = np.nan
    for n in COUNTS:
        for k, v in source(x, n).items():
            assert np.isfinite(v).all()
            np.testing.assert_array_equal(v, source(a, n)[k])
        np.testing.assert_array_equal(held(x, n), held(b, n))


def test_mirror_and_affine():
    x = next(null())[:2].reshape(-1, 512, 4)
    other = 3 * x + np.linspace(12, 50, 512)[None, :, None]
    for n in COUNTS:
        orig = source(x, n)["relation"]
        for y in (-x[:, :, [0, 2, 1, 3]], other):
            np.testing.assert_allclose(source(y, n)["relation"], orig, atol=2e-12)
            np.testing.assert_allclose(held(y, n), held(x, n), atol=1e-12)
    a = unit(np.random.default_rng(2).normal(size=(7, 16)))
    np.testing.assert_allclose(
        gram(gram(a[..., None]).reshape(len(a), -1)), gram(a) ** 2, atol=1e-12
    )


def test_synthetic():
    a, b = universe(1), universe(-1)
    assert a.shape == b.shape == (128, 8) and np.max(abs(a @ b.T)) == 6
    amp = np.random.default_rng(5).uniform(0.7, 1.3, size=a.shape)
    x = candles(a, amp).reshape(len(a), 8, 8, 4)
    mid = (x[..., 1] + x[..., 2]) * 0.5
    np.testing.assert_allclose(
        edges(gram(unit(remove_line(mid)))), relation(a), atol=1.0e-11
    )
    m = build()
    tape = torch.tensor(
        np.concatenate([candles(a, amp), candles(-a, amp)]), dtype=torch.float32
    )
    loss, _ = objective(
        m,
        tape,
        torch.tensor(a * amp).float(),
        torch.tensor(relation(a)).float(),
        "joint",
    )
    loss.backward()
    assert all(
        torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in m.parameters()
    )


def test_swap_and_example():
    x = next(null())[:2]
    for n in COUNTS:
        p = np.array([np.arange(n)[::-1]] * 2)
        a, t = scores(x, n, p)
        b, u = scores(x[:, [0, 8, 7, 6, 5, 4, 3, 2, 1]], n, p)
        for name in a:
            np.testing.assert_allclose(a[name], b[name][:, ::-1], atol=1e-12)
            np.testing.assert_allclose(accuracy(a[name], t), accuracy(b[name], u))
        np.testing.assert_allclose(accuracy(t, t * 0), 0.5)
    s = np.array([[1, 1, -1, -1], [1, -1, 1, -1]], float)
    assert np.linalg.norm(relation(s)[0] - relation(s)[1]) > 1
    # A single exceptional sign is an additive row+column change and vanishes.
    np.testing.assert_allclose(
        relation(np.array([[1, 1, 1, -1]], float)), 0, atol=1e-12
    )
