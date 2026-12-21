import numpy as np
from src.pairs import parents, exact, W, observe, assign, relative, compare


def artificial():
    a = np.empty(4 * 600, dtype=[("m", "<i4"), ("x", "<f8", 7)])
    a["m"] = np.tile(np.arange(600), 4) + np.repeat(np.arange(4) * W, 600)
    r = np.random.default_rng(9).normal(size=(len(a), 7))
    r[:, 1] = r[:, :4].max(1)
    r[:, 2] = r[:, :4].min(1)
    a["x"] = 100 * np.exp(r * 0.001)
    return a


def test_gaps():
    a = artificial()
    x, y = exact(a["m"], W)
    assert len(x) == 1800 - 511 and np.all(y - x == 600)
    t = 2 * a["m"][:1200]
    t[600:] -= W
    t[640] += 1
    assert np.array_equal(exact(t, W)[0], np.arange(41, 89))
    t[890] += 1
    assert len(exact(t, W)[0]) == 0


def test_qualification():
    a = artificial()
    r = [
        ("rb", "rb1", 1, "train", 0, len(a)),
        ("rb", "rb2", 1, "train", 0, len(a)),
        ("xx", "yy", 1, "dev", 0, len(a)),
    ]
    rows = parents(a, r)
    assert [v[3:5] for v in rows] == [(0, 600), (1112, 1712)]
    score, raw = observe(a, np.array([[0, 600], [1200, 1800]]))
    assert score.shape == (2, 7) and raw.shape == (2, 4)
    assert not parents(
        a, [("rb", "rb1", 1, "train", i, 600) for i in range(0, len(a), 600)]
    )


def test_assignment():
    r = np.random.default_rng(14).normal(size=(48, 2, 64, 8))
    x, y = r[:, :, 0], r[:, :, 1]
    plain = (
        (x[:, 0] * y[:, 0] + x[:, 1] * y[:, 1])
        - (x[:, 0] * y[:, 1] + x[:, 1] * y[:, 0])
    ).sum(1)
    assert np.allclose(plain, assign(x, y))
    assert np.allclose(-plain, assign(x[:, ::-1], y))
    r[:, :, 1::2] = r[:, :, ::2]
    assert (compare(r)[:, 0] > 0).all()
    assert (compare(np.repeat(r[:, :1], 2, 1)) == 0).all()


def test_two_reads():
    q = np.arange(-2048, 2048).reshape(2, 512, 4)
    assert np.all(relative(q) == 128)
    other = q.reshape(2, 8, 64, 4)[:, :, ::-1].reshape(2, 512, 4)
    assert np.all(relative(other) == -128)
