import json
import unittest
import numpy as np
from calibration import calibrate, scan, DENSE, PHASES, TIMES, bridge, fixed_reads
from check import artificial
from samples import fields, prices
from transport import (
    encode,
    restore,
    span,
    rotate_inputs,
    fixed,
    fixed_span,
    ceiling,
    residual,
    fit,
    predict,
    ratio,
)
from score import audit, queries, answers


def charts():
    rng = np.random.default_rng(873)
    d = rng.integers(-6, 7, (36, 512))
    c = d.cumsum(1) + 5000
    o = c - d
    w, h = rng.integers(0, 6, (2, 36, 512))
    return np.stack([o, np.maximum(o, c) + h, np.minimum(o, c) - w, c], 2)


class Pressure(unittest.TestCase):
    def setUp(self):
        self.p = prices(charts())
        self.x = fields(self.p)
        self.q = (0.11, -0.009, 64.0)

    def test_prior_counterexample(self):
        art = artificial()
        self.assertTrue(art["alias"]["same"])
        self.assertTrue(art["bare_time"]["same"])
        self.assertFalse(art["time"]["same"])

    def test_unit(self):
        np.testing.assert_array_equal(self.p, prices(charts() * 32))

    def test_roll(self):
        alt = self.p.copy()
        alt[:, 225:] += 30
        x = fields(alt)
        for q in ((0.0, 0.0, 0.0), self.q, (-0.322, 0.15, 8.0)):
            z = encode(x, q, float)
            np.testing.assert_allclose(restore(z, q), alt, atol=1.0e-8)
            np.testing.assert_allclose(restore(encode(x, q), q), alt, atol=0.08)
            rows = np.array([11, 4, 11])
            short = span(z, 169, 309, q, rows)
            np.testing.assert_allclose(
                short[:, [0, 2, 3]], rotate_inputs(x[rows, 169:309], q), atol=1.0e-8
            )
            np.testing.assert_allclose(
                fixed_span(fixed(x), 169, 309, rows),
                fixed_reads(x[rows, 169:309]),
                atol=0.05,
            )

    def test_whole_interval(self):
        z = encode(self.x, self.q)
        a = span(z, 23, 180, self.q, [0])
        z[:, 23:179, :] = np.nan
        np.testing.assert_array_equal(a, span(z, 23, 180, self.q, [0]))

    def test_no_future(self):
        alt = self.p.copy()
        alt[:, 200:] += 500
        a = np.array([[i, 5] for i in range(36)])
        q = {"k": self.q}
        r = queries(self.p, self.x, a, 96, q, False)[0]
        s = queries(alt, fields(alt), a, 96, q, False)[0]
        for key in r:
            np.testing.assert_array_equal(r[key], s[key])

    def test_bound(self):
        random = np.random.default_rng(252)
        y = random.normal(size=(350, 32))
        d = random.normal(size=(350, 1))
        y0 = residual(y, d)
        oracle = np.linalg.svd(y0, full_matrices=False)[0][:, :2]
        for data in [oracle, random.normal(size=(350, 6))]:
            x = np.column_stack([d, data])
            value = ratio(y, d, predict(x, fit(x, y, 2)))
            self.assertLessEqual(value, ceiling(y, d) + 1e-10)
            if data.shape[1] == 2:
                self.assertAlmostEqual(value, ceiling(y, d))

    def test_choices(self):
        self.assertEqual(len(set(DENSE)), len(TIMES) * (len(PHASES) - 1))
        self.assertTrue(set(TIMES) <= set(DENSE))
        y = bridge(self.x[:, :64, 0].cumsum(1))
        scores = scan(self.x[:, :64], y, 200.0)
        self.assertEqual(len(scores), 1040)
        for q in list(scores)[::37]:
            x = rotate_inputs(self.x[:, :64], q)
            self.assertAlmostEqual(
                scores[q], ratio(y, x, predict(x, fit(x, y))), places=8
            )

    def test_timing(self):
        y = np.array([[1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0]])
        np.testing.assert_array_equal(answers(y)[:, 2], [1.0, -1.0])

    def test_run(self):
        p = charts()

        def rows(start):
            return [
                (
                    str(i % 6),
                    "foo",
                    i * 512,
                    np.column_stack([np.arange(512) + (start + i) * 40320, p[i]]),
                )
                for i in range(36)
            ]

        qs, heads, early = calibrate(rows(0))
        for n in (64, 96):
            panel = audit(rows(200), n, qs, heads[n], early, 17)
            self.assertFalse(panel["eligible"])
            self.assertTrue(json.dumps(panel, allow_nan=False))
            self.assertLessEqual(
                panel["info"]["explained"]["both"], panel["info"]["ceiling"] + 1e-10
            )
