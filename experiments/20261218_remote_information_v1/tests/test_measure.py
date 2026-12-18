import itertools
import numpy as np
from src.measure import residual, regions, compare, qualify


def test_orbit():
    x = np.array(list(itertools.permutations([1.0, 2.0, -1.0])))
    v = residual(x)
    assert np.allclose(v.mean(0), 0)
    assert not np.allclose(v[0], v[2])
    assert np.allclose(residual(np.ones((2, 3))), 0)


def test_separation():
    x = np.random.default_rng(4).normal(size=(10, 512))
    y, l, r = regions(x)
    x[:, 224:288] = 100
    new, a, b = regions(x)
    assert not np.allclose(new, y) and np.array_equal(l, a) and np.array_equal(r, b)


def test_sign():
    x = np.random.default_rng(2).normal(size=(4, 2, 27))
    v = compare(x, x, x)
    assert np.all(v[:, 0] > 0)
    assert np.allclose(v[:, 0], -compare(x, x, x[:, ::-1])[:, 0])
    assert np.allclose(compare(x, x, x * 0)[:, 0], 0)


def test_addresses():
    ids = np.arange(12)
    pair = qualify(ids // 7, ids // 4, ids, ids[::-1])
    assert np.unique(pair).size == pair.size
    assert ((pair[:, 0] // 7) == (pair[:, 1] // 7)).all()
