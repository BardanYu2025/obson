"""Synthetic identities only."""

import unittest
import numpy as np
from inspect_price import (
    W,
    batch,
    coarse,
    features,
    fit,
    predict,
    turning,
    evaluate,
    pick,
    prices,
    legal,
)


class Tests(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(239)
        self.rows = []
        for i in range(36):
            a = np.zeros((512, 5), dtype=np.int64)
            a[:, 0] = np.arange(512) + i * 43500
            a[:, 1] = 10000 + g.integers(-10, 10, 512).cumsum()
            a[:, 4] = a[:, 1] + g.integers(-20, 21, 512)
            a[:, 2] = np.maximum(a[:, 1], a[:, 4]) + g.integers(0, 7, 512)
            a[:, 3] = np.minimum(a[:, 1], a[:, 4]) - g.integers(0, 7, 512)
            if not i:
                a[:, 1:] = 10101
            self.rows.append((i % 3, i, 0, a))

    def test_legal_and_zero(self):
        for d in W:
            q, f, y, c, w = next(batch(self.rows, d))
            self.assertTrue(np.isfinite(y).all())
            np.testing.assert_allclose(
                prices(y, c).reshape(len(q), 256, 4), q[:, 256:], atol=1e-12
            )
            x = prices(legal(4 * y - 2, c), c)
            self.assertTrue((x[:, :, 1] >= np.maximum(x[:, :, 0], x[:, :, 3])).all())
            self.assertTrue((x[:, :, 2] <= np.minimum(x[:, :, 0], x[:, :, 3])).all())
            np.testing.assert_allclose(x[:, 0, 0], c[:, 0], atol=1e-12)
            np.testing.assert_allclose(x[:, -1, 3], c[:, 3], atol=1e-12)

    def test_hidden_order_and_future_invariance(self):
        for d in W:
            mu = fit(self.rows[:24], d)
            cost = fit(self.rows[24:32], d, mu)
            row = self.rows[34]
            a = row[-1].copy()
            a[257 : 255 + d, 1:] = a[257 : 255 + d, 1:][::-1].copy()
            _, f, y, c, _ = next(batch([row], d))
            _, g, v, b, _ = next(batch([(*row[:3], a)], d))
            self.assertGreater(abs(y - v).max(), 0)
            np.testing.assert_array_equal(c, b)
            for left, r in zip(predict(c, f, mu, cost, d), predict(b, g, mu, cost, d)):
                for k in left:
                    np.testing.assert_array_equal(left[k], r[k])
            a[256 + d :, 1:] += 100
            _, changed, _, _, _ = next(batch([(*row[:3], a)], d))
            for k in f:
                np.testing.assert_array_equal(f[k][0], changed[k][0])
            self.assertTrue(
                len({f[k].shape[1] for k in ("wrong_query", "interlace", "joint")}) == 1
            )

    def test_two_period_fit_and_cost(self):
        for d in W:
            m = fit(self.rows[:24], d)
            r = fit(self.rows[24:30], d, m)
            e = evaluate(self.rows[30:], d, m, r)
            a = e["spend"]["scores"]
            self.assertLessEqual(
                max(x["raw"] for x in a.values()),
                e["guess"]["scores"]["bag"]["raw"] + 1e-9,
            )
            self.assertLessEqual(
                a["oracle"]["raw"], min(x["raw"] for x in a.values()) + 1e-9
            )

    def test_roles(self):
        # Both targets have zero mean. Context alone tells which one needs a bit.
        h = np.array([-1, -1, 1, 1])
        x = np.array([-1, 1, -1, 1])
        a = (np.arange(2) == (h > 0)[:, None]).astype(float)
        raw = x[:, None] * a
        np.testing.assert_array_equal(raw[h > 0].mean(0), [0, 0])
        np.testing.assert_array_equal(raw[h < 0].mean(0), [0, 0])
        self.assertEqual(np.mean((raw**2 * ~pick(a)).sum(1)), 0)
        self.assertEqual(np.mean((raw**2 * ~pick(np.ones_like(a))).sum(1)), 0.5)
        self.assertEqual(np.mean((raw**2 * ~pick(a[:, ::-1])).sum(1)), 1)

    def test_swap_timing(self):
        for d in W:
            q = next(batch(self.rows[1:2], d))[0].reshape(1, -1, d, 4)
            c = coarse(q)
            m = c.shape[1] // 2
            # reverse relative shape only while keeping amplitude, first and last two
            k = c.copy()
            k[:, :, 1:3] = [2000, -2000]
            k[:, :, 0] = 0
            x = features(k)
            k[:, m - 8 : m - 2, 3] = k[:, m - 8 : m - 2, 3][:, ::-1].copy()
            # Gaps can change. Test the order-specific products independently.
            z = features(k)
            np.testing.assert_allclose(
                x["joint"][0, -4:], -z["joint"][0, -4:], atol=1e-12
            )

    def test_turn(self):
        t = np.zeros((1, 512, 4))
        t[:, 256, 3] = 1
        a = t.copy()
        a[:, 256, 3] = -1
        s = turning(t, a)
        self.assertEqual(
            (s["eligible"][0], s["hit"][0], s["false"][0]), (True, False, 1)
        )
        self.assertEqual(turning(t, t)["hit"][0], True)


if __name__ == "__main__":
    unittest.main()
