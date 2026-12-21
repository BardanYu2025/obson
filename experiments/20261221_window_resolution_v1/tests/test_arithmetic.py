import numpy as np
import pytest
from src.resolution import panel
from src.transport import symbols, lengths, encode, decode


def test_detail():
    r = np.random.default_rng(8).integers(-15, 16, (32, 2, 512))
    z = panel(r)
    for t in (0, 1):
        x = r if t else abs(r)
        for k in (0, 1):
            v = []
            for j in range(288, 512):
                y = x[:, 0] - x[:, 1]
                w = j - 256 * k
                v.append(0.5 + 0.5 * np.sign(y[:, j] * y[:, w - 32 : w].sum(1)))
            assert np.allclose(np.mean(v, 0), z[:, 6 * t + 2 * k + 1])
            assert np.allclose(v[-1], z[:, 6 * t + 2 * k])


def test_lengths():
    g = np.random.default_rng(81)
    q = g.integers(-4096, 4096, (12, 512, 4))
    q[:4] = 0
    q[-1] = 2**22 - 1
    q[-1, :, :2] *= -1
    q[:, :, 2:] = np.abs(q[:, :, 2:])
    upper = symbols(q, True)
    for x in (q - 256, q + 256, q + g.integers(-256, 257, q.shape)):
        s = symbols(x)
        assert (upper >= s).all()
        n, w = lengths(s)
        assert (n <= lengths(upper)[0]).all()
        for rec, num in zip(x, n):
            b = encode(rec)
            assert len(b) == num and np.array_equal(decode(b), rec)
            with pytest.raises(ValueError):
                decode(b[:-1])


def test_ties_and_blinding():
    r = np.zeros((1, 2, 512))
    assert np.allclose(panel(r), [0.5, 0.5, 0.5, 0.5, 0, 0] * 2)
    r[0, 0, 479] = 10
    r[0, 0, -1] = 5
    assert panel(r)[0, 0] == 1 and panel(r)[0, 2] == 0.5
