import numpy as np
from src.run import pieces, compare, stat


def test_gap_isolation():
    for length in (64, 128):
        x = np.random.default_rng(length).normal(size=(5, 512, 4))
        a, b = pieces(x, length)
        assert a.shape == (5, 512 // length, length // 2, 4)
        z = x.reshape(5, -1, length, 4)
        z[:, :, length // 4 : 3 * length // 4] = 500
        z[:, :, 3 * length // 4, 0] = 66
        assert np.array_equal(pieces(x, length)[0], a)
        assert (b[:, :, 0, 0] == 0).all()


def test_exchange():
    x = np.random.default_rng(89).normal(size=(7, 512, 4))
    v, h = pieces(x, 64)
    np.testing.assert_allclose(compare(v, h), -compare(v, np.roll(h, 4, 1)), atol=1e-12)
    assert stat(np.ones((7, 3)), np.arange(7))["mean"] == [1, 1, 1]
