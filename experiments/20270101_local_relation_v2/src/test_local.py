"""Small exact controls using artificial values only."""

import unittest
import numpy as np
from local import (
    grid,
    ungrid,
    header,
    separate,
    targets,
    encode,
    invert,
    product,
    scores,
    details,
    estimate,
    CUTS,
)


class TestLocal(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(238)
        self.q = self.rng.normal(size=(4, 512, 4))
        self.r = self.rng.normal(size=(64, 8, 8))
        self.b = self.rng.normal(size=(64, 7))
        self.p = dict(
            joint=self.rng.normal(size=(7, 8, 8)),
            fixed=np.eye(8),
            k=self.rng.normal(size=(7, 8)),
            q=self.rng.normal(size=(7, 8)),
            lag=np.ones(7),
        )
        self.local = (self.rng.normal(size=(10, 8)), self.rng.normal(size=8))

    def test_pair(self):
        x, y = self.r[:, :7], self.r[:, 7]
        for b in (self.b, self.b * 0, self.b * 100):
            h, d = encode(x, y, b)
            np.testing.assert_allclose(invert(h, d, b), self.r, atol=1e-12)
            np.testing.assert_allclose((self.r**2).sum(1), (h * h).sum(1) + d * d)
            e = invert(h, 0 * d, b) - self.r
            np.testing.assert_allclose((e * e).sum(1), d * d, atol=1e-12)
            np.testing.assert_allclose(
                d * d, (y - product(b, x)) ** 2 / (1 + (b * b).sum(1)[:, None])
            )
            for i in (0, 3):
                n = np.r_[-b[i], 1.0]
                proj = np.eye(8) - np.outer(n, n) / (n @ n)
                np.testing.assert_allclose(
                    e[i] + self.r[i], proj @ self.r[i], atol=1e-12
                )

    def test_no_answer_in_scores_or_blind(self):
        q = self.q.copy()
        q.reshape(4, 128, 4, 4)[:, :, 1:3, :] += (
            self.rng.normal(size=(4, 128, 2, 4)) * 1.0e4
        )
        for a, b in zip(header(self.q), header(q)):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(abs(targets(q) - targets(self.q)).max(), 100)
        r = self.r.copy()
        r[:, 7] += 777
        for span in CUTS:
            a, b = separate(self.q, self.local)
            aa, bb = separate(q, self.local)
            np.testing.assert_array_equal(a, aa)
            s = scores(grid(b, span), self.p)
            t = scores(grid(bb, span), self.p)
            for name in s:
                np.testing.assert_array_equal(s[name], t[name])
            scale = {name: 0.2 for name in s}
            before, _ = estimate(self.r, s, scale, np.eye(8))
            after, _ = estimate(r, t, scale, np.eye(8))
            np.testing.assert_array_equal(before["read"], after["read"])
            self.assertGreater(abs(before["write"] - after["write"]).max(), 1)

    def test_address_and_swap(self):
        f = np.tile(np.arange(128)[None, :, None], (4, 1, 8))
        for s in CUTS:
            v = grid(f, s)
            np.testing.assert_array_equal(ungrid(v, s), f)
            self.assertTrue(
                (np.diff(v[:, :, 0], axis=1) == (1 if s == "near" else 16)).all()
            )
            b = scores(v, self.p)
            np.testing.assert_allclose(
                np.linalg.norm(b["write"], axis=1), np.linalg.norm(b["permute"], axis=1)
            )

    def test_signed_gradient(self):
        x, y = self.r[:, :7], self.r[:, 7]
        u = self.q[:, :128].reshape(64, 8, 4)
        a = self.rng.normal(size=(7, 4, 4))
        z = np.einsum("bia,iac,bc->bi", u[:, :7], a, u[:, 7])

        def risk(t):
            h, d = encode(x, y, z * t)
            return ((self.r - invert(h, 0 * d, z * t)) ** 2).sum() / len(x)

        step = 1e-6
        grad = -2 * np.einsum("bic,bc,bia,bd->iad", x, y, u[:, :7], u[:, 7]) / len(x)
        np.testing.assert_allclose(
            (risk(step) - risk(-step)) / (2 * step),
            (grad * a).sum(),
            rtol=1e-7,
            atol=1e-7,
        )
        self.assertLess(risk(-np.sign((grad * a).sum()) * step), risk(0))

    def test_single_hit_moved(self):
        q = np.zeros((2, 512, 4))
        q[:, :, 1] = 2
        q[:, :, 2] = -2
        q[:, 1, 3] = 0.5
        q[:, 4, 3] = 1
        r = details(q, targets(q))
        self.assertEqual(
            (r["hit"], r["false"], r["strong"], r["invalid"]), (2, 0, 2, 0)
        )
        t = targets(q).copy()
        self.assertFalse(np.shares_memory(q, t))
        t[:, 0, 3] = -0.5
        r = details(q, t)
        self.assertEqual((r["hit"], r["false"]), (0, 2))

    def test_isolated_exception(self):
        for n in (1, 7, 31, 127, 511):
            b = np.zeros((1, n))
            b[0, -1] = 1
            for j in {0, n - 1, n}:
                r = np.zeros((1, n + 1, 1))
                r[:, j] = 1
                h, d = encode(r[:, :n], r[:, n], b)
                np.testing.assert_allclose(invert(h, d, b), r, atol=1e-12)
                self.assertAlmostEqual(
                    float((d * d).sum()), 0.5 if j in (n - 1, n) else 0
                )


if __name__ == "__main__":
    unittest.main()
