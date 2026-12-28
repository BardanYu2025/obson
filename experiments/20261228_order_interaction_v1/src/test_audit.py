import unittest
import numpy as np
from audit import cuts, change, evidence, proof, preservation, summarize


def make():
    v = np.array([9, 10, 12, 11, 10, 7, 8, 10, 14])
    o, c = v[:-1], v[1:]
    return np.column_stack(
        [np.arange(len(o)), o, np.maximum(o, c), np.minimum(o, c), c]
    )


class Checks(unittest.TestCase):
    def test_cuts(self):
        x = make()
        self.assertEqual(cuts(x), (1, 4, 7))
        new = change(x, cuts(x))
        self.assertEqual(new[:, 4].tolist(), [10, 7, 8, 10, 12, 11, 10, 14])
        self.assertEqual(evidence(x)[1], 6)
        np.testing.assert_array_equal(evidence(x)[0], -evidence(new)[0])
        x[4:, 0] += 100
        self.assertIsNone(cuts(x))

    def test_clock(self):
        x = make()
        x[1, 1] += 1
        self.assertIsNone(cuts(x))

    def test_math(self):
        x = proof()
        self.assertAlmostEqual(x["independent"]["log_interaction"], 0)
        self.assertAlmostEqual(x["independent"]["same_probability"], 0.68)
        self.assertGreater(x["interaction"]["gain_nats"], 0)
        self.assertGreater(x["normalize_before_cross"], 0)
        self.assertAlmostEqual(x["interaction"]["initial_gradient"], -0.6)
        self.assertEqual(x["multiply"], 1)

    def test_stat(self):
        r = summarize(
            [("a", 1, (np.array([0, 1, -1]), 6), (np.array([1, -1, -1]), 7))],
            np.random.default_rng(2),
        )
        a = r["attacks"]["product"]
        self.assertEqual([v["p"] for v in a.values()], [0.5, 0.0, 1.0])

    def test_precision(self):
        a = preservation()
        self.assertEqual(a["mixed"]["different"], 0)
        self.assertGreater(a["different_inverse"]["different"], 0)
