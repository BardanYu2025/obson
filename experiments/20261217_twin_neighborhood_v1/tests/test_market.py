import numpy as np
from src.market import questions, agreement, scores, basis


def test_orient():
    a = np.arange(6)[None, None, :]
    np.testing.assert_allclose(agreement(np.concatenate([a, a], 1)), [[1, 1]])
    np.testing.assert_allclose(agreement(np.concatenate([a, -a], 1)), [[0, 0]])
    np.testing.assert_allclose(agreement(np.zeros((1, 2, 6))), [[0.5, 1 / 6]])


def test_temporal():
    rows = [("p", "a", "b", 0, 0, k * 50000, k * 50000 + 512, k) for k in range(24)]
    ids = questions(rows)
    assert np.all(ids[:, 1:] < ids[:, :1])
    assert all(len(set(x)) == 7 for x in ids)
    np.testing.assert_allclose(basis(16).T @ basis(16) / 512, np.eye(16), atol=1.0e-12)
    q = np.random.default_rng(371).normal(size=(24, 2, 33))
    s = scores(q, ids)
    q[:, 0] += 2
    assert np.array_equal(s[:, 1], scores(q, ids)[:, 1])
