from itertools import permutations, product

import numpy as np
import exposure as e


def test_crossing_ties_and_pivot():
    a = np.arange(5)[None, None, :]
    b = np.array([[[0, 2, 5, 3, 2, 4]]])
    r = e.rank(a, b)
    np.testing.assert_allclose(r[0, 0, 0], [0.1, 0.5, 1, 0.7, 0.5, 0.9])
    np.testing.assert_allclose(e.crossings(r, 1), 0.36)
    np.testing.assert_allclose(e.returns(r, 1), 0.125)
    np.testing.assert_allclose(e.rank(-a, -b), 1 - r)
    np.testing.assert_allclose(e.touch(a, b, b), 5 / 30)


def test_uniform_permutations():
    for vals in ((1, 2, 1, 2), (2, 3, 3, 3), (1, 15, 2, 10)):
        all_rows = np.array(list(permutations(vals)))
        for k in (1, 2, 3):
            assert np.isclose(
                e.crossings(all_rows, k).mean(), e.exchange(np.array(vals))
            )
        assert np.isclose(e.returns(all_rows, 1).mean(), e.exchange(np.array(vals)) / 2)


def test_early_is_not_late():
    rng = np.random.default_rng(111)
    x = rng.integers(0, 100, (6, 512, 4))
    a = e.job(x)
    x[:, 256::2] += 4000
    b = e.job(x)
    for k in e.TESTS + ("early_only", "own", "late_only"):
        np.testing.assert_allclose(a[k], b[k])
    assert not b["cross"].any()
    assert a["cross"].any()
    x[:, 1::2, 3] += 3
    c = e.job(x)
    np.testing.assert_allclose(c["cross"], b["cross"])


def test_same_bag_different_process():
    old = np.ones((1, 4, 32))
    z = np.tile([0, 2], 16)[None, None].repeat(4, 1)
    x, p = e.flow(old, z)
    y, q = e.flow(old, np.sort(z))
    np.testing.assert_allclose(p, q)
    assert np.max(abs(x - y)) > 0.01
    assert np.all(e.returns(e.rank(old, z), 1) == 1)
    assert not e.returns(e.rank(old, np.sort(z)), 1).any()


def test_zero_invariance_and_reference():
    x = np.ones((12, 512, 4))
    a = e.job(x)
    assert not a["cross"].any()
    assert not a["back"].any()
    np.testing.assert_allclose(a["touch"], 0.25)
    x = np.random.default_rng(26).integers(1, 10, x.shape)
    x[:, :, 1] = x.max(2)
    x[:, :, 2] = x.min(2)
    a = e.job(x)
    b = e.job(230 - 2 * x[:, :, [0, 2, 1, 3]])
    for k in (*e.SOURCES, *e.TESTS):
        np.testing.assert_allclose(a[k], b[k], atol=1e-12)
    for i, j in product(range(4), repeat=2):
        o = x[0, 64 * i : 64 * i + 64 : 2, 1:3].sum(-1)
        now = x[0, 256 + 64 * j : 320 + 64 * j : 2, 1:3].sum(-1)
        r = np.array([np.sign(t - o).mean() for t in now])
        u, _ = e.flow(
            (x[:, :, 1] + x[:, :, 2])[:1, :256:2].reshape(1, 4, 32),
            (x[:, :, 1] + x[:, :, 2])[:1, 256::2].reshape(1, 4, 32),
        )
        assert np.isclose(
            u[0, i, j], np.mean([np.mean(abs(r[d:] - r[:-d])) / 2 for d in (1, 4, 16)])
        )


def test_panel_code():
    y, stress, b, v, empty = e.analyze([next(iter(e.walks()))], None)
    a = e.verdict(y, np.ones_like(stress, bool), np.arange(len(stress)), 513, empty)
    assert a["groups"] == 32 and b.shape == (16, 4) and 0 < v < 1
    for k in (*e.TESTS, "cross"):
        assert len(a["test"][k]["lower"]) == 4
