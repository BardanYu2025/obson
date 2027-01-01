import unittest
import numpy as np
from market import (
    residual,
    codes,
    decode,
    menu,
    select,
    recover,
    batch_stats,
    history_gram,
    gradient,
    ARMS,
    tree,
    metrics,
)


class Checks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(121)
        self.q = rng.normal(size=(4, 512, 4))
        self.base = np.diag([0.55, 0.35, 0.10])
        self.extra = rng.normal(size=(7, 3))
        self.c = (history_gram(self.q[:, :256]) + self.base) / 2
        self.x = codes(residual(self.q[:, 256:]))

    def test_menu(self):
        # Direct finite sequence. A duplicate is not a second independent observation.
        m = tree(np.array([[2.0, 1.0, 3.0]]))
        np.testing.assert_allclose(
            (m @ np.array([1.0, 3.0, 7.0]))[0], [26 / 6, -5.0, -4.0]
        )
        for name in ARMS:
            for ex in [None, self.extra]:
                w = menu(name, self.c, self.base, ex)
                a = select(w, self.c)
                w = w[np.arange(4)[:, None], a]
                for k in (1, 2, 3):
                    u = w[:, :k]
                    z = recover(u, self.c, u @ self.x)
                    np.testing.assert_allclose(u @ z, u @ self.x, atol=1e-10)
                np.testing.assert_allclose(z, self.x, atol=1e-10)

    def test_grad(self):
        g = history_gram(self.q[:, :256])

        def diff(t):
            c = self.base[None] + t * (g - self.base)

            def d(name):
                w = menu(name, c, self.base, None)[:, :1]
                return ((self.x - recover(w, c, w @ self.x)) ** 2).sum((1, 2))

            return d("signed") - d("fixed")

        h = 1e-5
        np.testing.assert_allclose(
            (diff(h) - diff(-h)) / (2 * h),
            gradient(self.base, g, self.x),
            atol=5e-7,
            rtol=1e-7,
        )

    def test_no_later(self):
        q = self.q.copy()
        q[:, 256:] *= 1e5
        np.testing.assert_array_equal(
            history_gram(q[:, :256]), history_gram(self.q[:, :256])
        )
        np.testing.assert_allclose(decode(self.x), residual(self.q[:, 256:]))
        a = batch_stats(self.q, self.base, self.extra)
        self.assertLess(a["10/fixed/3/max"].max(), 1e-8)

    def test_turn(self):
        a = np.zeros((2, 256, 4))
        a[0, 3, 3] = 1
        a[1, 4, 3] = -2
        r = metrics(a, a)
        self.assertEqual(sum(r["unknown_hit"]), 1)
        self.assertEqual(sum(r["rare_hit"]), 2)
        self.assertEqual(sum(r["false"]), 0)
        self.assertEqual(sum(metrics(a, -a)["false"]), 2)


if __name__ == "__main__":
    unittest.main()
