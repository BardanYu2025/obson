import numpy as np
from src import search as s


def test_examples():
    y = np.tile([-1, 0, 1], 40)
    d = s.supports(y, np.random.default_rng(5))
    assert d.shape == (32, 2, 16)
    for a, b in d:
        assert min(len(set(a)), len(set(b))) == 16
        assert (y[a] == 1).all() and (y[b] == -1).all()
    kernel = np.outer(y, y)
    np.testing.assert_allclose(s.ranks(kernel, d), np.repeat(2 * y[:, None], 32, 1))


def test_ties_and_cells():
    y = np.tile([-1, 0, 1], 16)
    prod = np.tile(np.repeat([0, 1], 12), 2)
    block = np.repeat([0, 1], 24)
    for v, expected in [(y, 1), (-y, 0), (0 * y, 0.5)]:
        credit, den, top = s.score(y, v[:, None], prod, block)
        assert (den == 2).all() and np.allclose(credit, expected * 2)


def test_window_invariant():
    p = np.tile(np.arange(512), (6, 1))
    a = s.labels(p)
    p[:, :384] = 999
    b = s.labels(2 * p + 1010)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert np.all(a["repeated"] == -1)
    assert np.all(a["sustained"] == 1)
    assert np.all(a["order"] == -1)
    assert np.all(s.labels(np.ones_like(p))["order"] == 0)


def test_nonsupervised_features():
    q = 100000 + np.random.default_rng(11).integers(0, 1000, (12, 512, 4))
    q[:, :, 1] = q.max(2)
    q[:, :, 2] = q.min(2)
    features = s.fixed(q)
    assert all(x.shape == (12, 256) for k, x in features.items() if k != "byte")
    assert features["byte"].shape == (12, 512)
    for x in features.values():
        assert np.isfinite(s.similarity(x[:6], x[6:])).all()


def test_synthetic_folds():
    n = 27 * 2 * 12
    prod = np.tile(np.repeat(["x", "y"], 12), 27)
    block = np.repeat(np.arange(27), 24)
    rng = np.random.default_rng(55)
    designs = {
        k: rng.normal(size=(n, 8))
        for k in [
            "byte",
            "price",
            "dedicated",
            "ohlc",
            "mixed",
            "crop_mixed",
            "current42",
            "current43",
            "first42",
            "first43",
            "current_zero42",
            "current_zero43",
        ]
    }
    base = dict(
        x=designs, product=prod, block=block, y={"test": np.tile([-1, 0, 1], n // 3)}
    )
    a = s.evaluate(base, base)
    assert a["tasks"]["test"]["current42"]["cells"] == 54
