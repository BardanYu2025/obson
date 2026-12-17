import numpy as np
from src.questions import frames, parts, pick, answer, cosine, mixed
from src.run import evaluate, values
from src.lift import Memory


def test_conflicting_answers():
    rng = np.random.default_rng(10494)
    for kind in (False, True):
        x, y = mixed(rng, kind)
        assert x.shape == (7, 512, 4) and y[0] != y[1]
        assert not x[:, 0, 0].any()
        assert np.isfinite(x).all()


def test_no_test_label_in_fit():
    rng = np.random.default_rng(19)
    labels = rng.integers(6, size=(2, 6))
    bank = rng.normal(size=(3, 6, 6))
    q = rng.normal(size=(3, 8, 6))
    a = answer(q, np.zeros((2, 8), int), bank, labels)[2]
    b = answer(q, np.ones((2, 8), int), bank, labels)[2]
    assert a == b
    truth = np.arange(6)
    m = np.stack([np.eye(6), np.eye(6)[::-1]])
    assert pick(m, truth)[0] == 0 and pick(m, truth[::-1])[0] == 1


def test_geometry():
    x = np.random.default_rng(2431).normal(size=(7, 2048))
    a, b = parts(x)
    np.testing.assert_allclose(x @ x.T, a @ a.T + b @ b.T, rtol=1.0e-10, atol=1.0e-10)
    assert cosine(x).shape == (1, 6)


def test_independent_fixture():
    s = dict(frames(800, 3))
    q = dict(frames(2123, 4))
    results = evaluate(s, q)
    results.update(evaluate(s, q, Memory(True)))
    for v in results.values():
        y = values(v, False)
        assert y.shape == (5, 4)
        assert (y[:2].sum(0) <= 1.0).all()
