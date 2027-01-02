import unittest
import numpy as np
from action import (
    signature,
    fields,
    encode,
    between,
    join,
    prices,
    read_price,
    training_fit,
    truth,
)
from check import audit, fit
from controls import demonstration


def paths():
    r = np.random.default_rng(873)
    v = r.integers(-4, 5, (14, 512, 4))
    d, g, h, low = v.transpose(2, 0, 1)
    c = d.cumsum(1) + 10000
    o = c + g - d
    return np.stack(
        [o, np.maximum(c, o) + abs(h), np.minimum(c, o) - abs(low), c], axis=2
    )


class Test(unittest.TestCase):
    def setUp(self):
        self.p = prices(paths())
        self.x = fields(self.p)
        self.q = np.array([2.0, 0.3, 0.4, 0.5, 0.6, 0.7, -0.8])
        self.z = encode(signature(self.x), self.q, float)

    def test_recover(self):
        for n in (1, 2, 37, 511, 512):
            np.testing.assert_allclose(
                read_price(self.z[:, :n], self.q), self.p[:, :n], atol=2e-8, rtol=0
            )
        np.testing.assert_allclose(self.p, prices(paths() * 8), atol=0, rtol=0)

    def test_flat(self):
        zero = fields(0 * self.p)
        self.assertTrue(
            (read_price(encode(signature(zero), self.q), self.q) == 0).all()
        )

    def test_composition(self):
        def one(a, b):
            return encode(signature(self.x[:, a:b])[:, -1], self.q, float)

        a, b, c = one(0, 7), one(7, 212), one(212, 512)
        xl = join(join(a, 7, b, 205, self.q), 212, c, 300, self.q)
        xr = join(a, 7, join(b, 205, c, 300, self.q), 505, self.q)
        for item in (xl, xr):
            np.testing.assert_allclose(item, self.z[:, -1], atol=1e-8, rtol=1.0e-11)
        np.testing.assert_allclose(
            between(self.z[:, 6], 7, self.z[:, 211], 212, self.q),
            b,
            atol=1.0e-8,
            rtol=0,
        )

    def test_wick(self):
        p = self.p.copy()
        p[:, 244, 1:3] = p[:, 244, 1:3] + np.array([7.0, -7.0])
        other = p.copy()
        other[:, 244, 1:3] += 2
        q = self.q.copy()
        q[0] = 0
        a, b = [encode(signature(fields(v)), q, float) for v in (p, other)]
        np.testing.assert_allclose(a, b, atol=1.0e-8, rtol=0)
        with self.assertRaises(ValueError):
            read_price(a, q)

    def test_synthetic(self):
        self.assertAlmostEqual(demonstration()["joint"], 1.0)

    def test_moments(self):
        x = self.x[0, :19]
        v = np.c_[x[:, :3], np.ones(len(x))]
        for i, (a, b) in enumerate(zip(*np.triu_indices(4, 1))):
            target = sum(
                v[j, a] * v[k, b] - v[k, a] * v[j, b]
                for j in range(19)
                for k in range(j + 1, 19)
            )
            self.assertAlmostEqual(target, signature(x)[-1, 4 + i])

    def test_spectral(self):
        x = signature(self.x)[:, -1, 3:]
        y = self.p[:, -1, :]
        q, curve, score = training_fit(x, y, list(range(7)))
        mat = y.T @ x @ np.linalg.pinv(x) @ y
        self.assertAlmostEqual(score[0], np.linalg.eigvalsh(mat)[-1] / (y * y).sum())

    def test_no_future(self):
        p = self.p.copy()
        p[:, 301:, 3] += 20
        z = encode(signature(fields(p)), self.q, float)
        np.testing.assert_array_equal(z[:, :301], self.z[:, :301])
        m = np.array([[1, 5], [3, 160]])
        np.testing.assert_array_equal(truth(p, m, 64)[0], truth(self.p, m, 64)[0])

    def test_complete(self):
        p = paths()

        def rows(b):
            return [
                (
                    str(i % 6),
                    "contract",
                    512 * i,
                    np.column_stack([np.arange(512) + (i + b) * 40320, p[i % len(p)]]),
                )
                for i in range(60)
            ]

        models, early = fit(rows(0))
        r = audit(rows(200), 64, models, early)
        self.assertEqual(r["price"]["joint"]["bars"], 60 * 512)
        self.assertEqual(r["n"], 60 * 7)
        self.assertFalse(r["eligible"])
        r = audit(rows(200), 96, models, early)
        self.assertEqual(r["n"], 60 * 5)
