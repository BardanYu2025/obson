import numpy as np
from screen import layout, truth, contexts, laws, P, COLS, weights, utility
from checks import observations, algebra, artificial


def test_same_queries_after_hidden_changes():
    for h in (8, 32, 128):
        i, s = layout(h)
        a = artificial(h, "shape")[0]
        b = a.copy()
        b[:, i.ravel()] = np.nan
        views = contexts(a, i, s, True)
        for k, x in contexts(b, i, s, True).items():
            assert np.isfinite(x).all()
            np.testing.assert_array_equal(x, views[k])
        a[:, i.ravel()] = 0
        x, _, _ = truth(a, i, s)
        assert (x == 0).all()


def test_orientation_and_scale():
    for h in (8, 32, 128):
        i, s = layout(h)
        r = np.random.default_rng(h)
        a = r.normal(size=(11, 512, 4))
        x, m, u = truth(a, i, s)
        y, n, v = truth(-a[:, :, P], i, s)
        np.testing.assert_allclose(x, n)
        np.testing.assert_allclose(y, m)
        # Price-equivariance of the bridge and reversal with opening and closing exchanged.
        y, _, _ = truth(a[:, ::-1][:, :, [3, 1, 2, 0]], i, s)
        z = x.reshape(len(a), -1, 4)[:, ::-1][:, :, [3, 1, 2, 0]]
        np.testing.assert_allclose(z.reshape(x.shape), y, atol=1e-12)
        c = artificial(h, "shape")[0]
        x, m, u = truth(c, i, s)
        c[:, i] *= r.uniform(0.1, 20, (len(c), len(i), 1, 1))
        y, _, v = truth(c, i, s)
        np.testing.assert_allclose(x, y, atol=1.0e-12)
        assert not np.allclose(u, v)


def test_psd_and_swap():
    a = np.random.default_rng(193).normal(size=(1, 18, 512, 4))
    r = truth(a[0], *layout(32))
    grams = laws(*(v[None] for v in r))
    w = weights(a[:, :2, :16, 0])
    for G in grams.values():
        assert np.linalg.eigvalsh(G).min() >= -1e-10
        np.testing.assert_allclose(utility(w, G)[:, 0], -utility(w[:, ::-1], G)[:, 0])
        np.testing.assert_allclose(utility(w * 0 + 1 / 16, G), 0, atol=1e-12)


def test_proof():
    m = algebra()
    assert m["synthetic_f32_max"] < 1e-6
    assert m["directional_error"] < 1e-7 and m["gradient_norm"] > 0
    assert m["zero_target_gradient"] == 0


def test_worlds():
    for v in observations().values():
        for k, c in [("shape", COLS[0]), ("signed", COLS[1]), ("scale", COLS[2])]:
            assert v[k][c]["skill"] > 0 and v[k][c]["alignment"] > 0
            assert abs(v[k][c]["near_only"]) < 1e-12
        for col in COLS:
            assert abs(v["independent"][col]["alignment"]) < 1e-12
        for k, c in [("scale", COLS[0]), ("scale", COLS[1]), ("signed", COLS[0])]:
            assert abs(v[k][c]["alignment"]) < 1e-12
