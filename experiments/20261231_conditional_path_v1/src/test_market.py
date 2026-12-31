import numpy as np
from market import permute, changed, marks, score, summarize


def sample():
    g = np.random.default_rng(60)
    delta = g.integers(-4, 5, (21, 128))
    gap = np.zeros_like(delta)
    gap[:, 17] = -30
    gap[:, 62] = 10
    h = (delta + gap).cumsum(1) + 1000
    o = h - delta
    p = np.stack((o, np.maximum(o, h) + 1, np.minimum(o, h) - 1, h), 2)
    tm = np.tile(np.arange(128), (len(p), 1))
    tm[:, 97:] += 100
    return p, tm, g


def test_intact():
    for k in (1, 8):
        p, tm, g = sample()
        r, idx = permute(p, tm, k, g)
        assert (np.sort(idx, axis=1) == np.arange(128)).all()
        assert (np.diff(idx.reshape(len(p), -1, k), axis=2) == 1).all()
        for t in [17, 62, 97]:
            assert np.array_equal(
                idx < t, np.broadcast_to(np.arange(128) < t, idx.shape)
            )
        assert np.array_equal(
            r - r[:, :, :1],
            np.take_along_axis(p - p[:, :, :1], idx[:, :, None], axis=1),
        )
        assert not np.array_equal(r, p)


def test_answers():
    p, tm, g = sample()
    for k in (1, 8):
        r, m, u = changed(p, tm, k, marks(p), g)
        assert m.mean() > 0 and (marks(p) == marks(r)).all() and (m[u == 1] == 0).all()
        r, m, u = changed(p, tm * 3, k, marks(p), g)
        assert (m == 0).all() and np.array_equal(p, r)


def test_scores():
    p = np.ones((5, 4, 128, 4))
    assert np.allclose(score(p, np.tile([1.0, 0.0, 0.0], (5, 1))), 1 / 3)
    m = np.array([[1, 0, 1, 0.5, 0.4, 0.2, 1], [2, 0, 0.25, 0.5, 0.4, 0, 0]])
    assert summarize(m)["gain"] == 0.125
