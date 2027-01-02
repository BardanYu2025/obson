import unittest
import numpy as np
from checks import controls
from windows import views
from margins import project, channels, inner, delta, sums, book, effects, SIG
from itertools import permutations


class Test(unittest.TestCase):
    def test_sparse(self):
        from check import index

        m = np.zeros((4, 6), dtype=int)
        m[:, 2] = [0, 1, 8, 11]
        a = np.arange(4)
        data = m, a, a, a
        s = np.array([0, 1, 4, 8, 11])
        x = index(data, s)
        np.testing.assert_array_equal(x[0][:, 2], [0, 1, 3, 4])
        for i in range(1, 4):
            self.assertIs(data[i], x[i])
        np.testing.assert_array_equal(m[:, 2], [0, 1, 8, 11])
        np.testing.assert_array_equal(index(data, np.arange(12))[0], m)
        for s in ([0, 1, 4, 8], [0, 1, 4, 11]):
            with self.assertRaisesRegex(ValueError, "missing early"):
                index(data, np.array(s))

    def test_controls(self):
        self.assertEqual(controls()["pure"]["interaction"], 0.375)

    def test_projection(self):
        a = np.random.default_rng(580).random((2, 4, 16, 16))
        f = project(a)
        np.testing.assert_allclose(project(f), f)
        np.testing.assert_allclose(inner(a - f, f), 0, atol=1e-11)
        h = []
        for p in permutations(range(4)):
            ix = np.arange(16).reshape(4, 4)[list(p)].ravel()
            h.append(a[:, :, ix, :][:, :, :, ix])
        np.testing.assert_allclose(np.mean(h, axis=0), f)
        self.assertAlmostEqual(
            float(np.max(abs(channels(a[:, :, :4, :4])["order"]))), 0
        )

    def test_no_leak(self):
        x = np.random.default_rng(3).integers(1, 50, (50, 6, 4, 4))
        snapshot = views(x)
        x[:, 3] = 1000
        for old, now in zip(snapshot, views(x)):
            np.testing.assert_array_equal(old, now)
        x[:, 4:] += 200
        for old, now in zip(snapshot, views(x)):
            np.testing.assert_array_equal(old, now)

    def test_residual_witness(self):
        z = np.random.default_rng(1).normal(size=(5, 4, 4, 4))
        f = delta(z)
        v = z - SIG[None, :, None, None] * f[:, None]
        np.testing.assert_allclose(delta(v), 0, atol=1e-13)
        np.testing.assert_allclose(
            inner(z, z).mean(1) - inner(v, v).mean(1), inner(f, f)
        )

    def test_scores(self):
        rng = np.random.default_rng(578)
        n = 256
        y = rng.integers(0, 3, (n, 16))
        m = np.tile(np.arange(6), (n, 1))
        m[:, 2] = 0
        m[:, 3] = np.arange(n) % 4
        w = np.ones(n)
        h = sums(m, y, w, 3, 1)
        tab = book(h)
        e = effects(m, y, 3, tab)
        for z in [*e.values()]:
            self.assertTrue(np.isfinite(z).all())
        p = tab[0][0][m[:, 3]]
        v = (y[:, :, None] > y[:, None, :]).astype(float)
        d = SIG[m[:, 3], None, None] * delta(tab[0])[0]

        def brier(q):
            return ((v - q) ** 2).sum() / (n * 16 * 15)

        self.assertAlmostEqual(e["all"].mean(), brier(p - d) - brier(p))
        ctrl = p.mean(0, keepdims=True)
        self.assertAlmostEqual(e["sum_all"].mean(), brier(ctrl) - brier(p - d))
        np.testing.assert_allclose(e["order"] + e["bag"], e["all"], atol=1.0e-12)
