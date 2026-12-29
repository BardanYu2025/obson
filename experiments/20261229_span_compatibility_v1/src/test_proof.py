import numpy as np
from certificate import basis, contributions, delta, embed, logs, phases, score


def test_native_size_and_crop():
    q = logs(100)[:3]
    for n in (64, 96, 128, 192, 256, 384, 512):
        z = embed(q[:, -n:])
        assert z.shape == (3, 4076)
        np.testing.assert_array_equal(
            z[:, :2048].reshape(3, 512, 4)[:, -n:] + q[:, -n : -n + 1, :1], q[:, -n:]
        )


def test_phases():
    x, y = logs(129)[:3], logs(130)[:3]
    for n in (96, 192, 384):
        v = phases(x, n, True)
        assert not np.any(delta([a[:, -n:] for a in v]))
        z = embed(y)
        g, e = contributions(x, y, n)
        assert e < 1e-8
        np.testing.assert_allclose(
            (z * delta([embed(a) for a in v])).sum(-1), g["full"], atol=1e-8
        )
        np.testing.assert_allclose(
            score(basis(x, n, "nested"), basis(y, n, "nested")),
            g["difference"],
            atol=1e-8,
        )


def test_commutation():
    x, y = logs(22)[:4], logs(33)[:4]
    table = [
        [(embed(a) * embed(b)).sum(-1) for a in phases(x, 128, True)]
        for b in phases(y, 64, True)
    ]
    np.testing.assert_allclose(
        delta(list(map(delta, table))), delta(list(map(delta, zip(*table)))), atol=1e-8
    )
