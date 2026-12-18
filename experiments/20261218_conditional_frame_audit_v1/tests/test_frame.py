import numpy as np
import pytest
from src.frame import (
    bars,
    write,
    read,
    encode_basis,
    shape,
    visible,
    lookup,
    triplets,
    bootstrap,
)


def paths(n=32):
    g = np.random.default_rng(378)
    x = g.normal(size=(n, 512, 4)).cumsum(1) * 0.01 + 100
    x[:, :, 1] = x.max(2) + 0.05
    x[:, :, 2] = x.min(2) - 0.05
    return x


def test_recover():
    y, x = bars(paths())
    np.testing.assert_allclose(shape(x), y, atol=1.0e-10)


@pytest.mark.parametrize("protect", [False, True])
def test_frame(protect):
    y = bars(paths())[1]
    spec = encode_basis(y[:24], protect)
    q = read(write(y[24:], spec, False), spec)
    np.testing.assert_allclose(spec[2].T @ spec[2], np.eye(24), atol=1e-12)
    gap = (q - y[24:])[:, :, 0].reshape(8, 64, 8).sum(-1)
    assert (np.max(abs(gap)) < 1.0e-8) == protect
    assert write(y[24:], spec).shape == (8, 64, 24)


def test_unseen_untouched():
    train = paths()
    spec = encode_basis(bars(train)[1], True)
    x = train[:30].copy()
    a, h = visible(x)
    score = lookup(x, spec)
    x.reshape(30, 64, 8, 4)[:, 1::2] *= np.linspace(0.9, 1.2, 8)[None, None, :, None]
    u, v = visible(x)
    assert np.array_equal(a, u) and not np.array_equal(h, v)
    assert np.array_equal(score[:, 1:], lookup(x, spec)[:, 1:])
    assert not np.allclose(score[:, 0], lookup(x, spec)[:, 0])


def test_pairs():
    i = np.arange(40)
    p = i % 2
    b = i // 14
    row = triplets(i, p, b, 10 * i)
    assert (np.ptp(p[row], axis=1) == 0).all()
    assert (np.ptp(b[row], axis=1) == 0).all()
    a = bootstrap(np.ones((40, 2)), b, lambda x: x)
    assert a["interval"] == [[1.0, 1.0], [1.0, 1.0]]


def test_conditioned_frame():
    x = bars(paths(48))[1]
    z = encode_basis(x[:36], "conditional")
    q = read(write(x[36:], z, False), z)
    np.testing.assert_allclose(q[:, :, 0], x[36:, :, 0], atol=1.0e-10)
    np.testing.assert_allclose(shape(q)[:, :, 3], shape(x[36:])[:, :, 3], atol=1.0e-10)
    y = read(write(q, z, False), z)
    np.testing.assert_allclose(q, y, atol=1.0e-10)
    assert np.linalg.norm(q - x[36:]) > 1.0e-5
