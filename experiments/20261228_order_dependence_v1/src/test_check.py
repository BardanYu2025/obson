import unittest
import numpy as np
from check import pairs, evaluate, BLOCK, CUTOFF, response
from orbit import cuts, change


class Matched(unittest.TestCase):
    def test_pairs(self):
        rows = [(6, 4, "a", 4), (4, 3, "c", 3), (8, 6, "z", 6), (10, 9, "w", 9)]
        self.assertEqual(list(pairs(rows)), [(3, 6)])

    def test_interaction(self):
        v = np.array([[1.0, 2.0], [-1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
        w = np.array([[1.0, -1.0], [3.0, 0.0], [1.0, 1.0], [-1.0, -1.0]])
        b = (CUTOFF // BLOCK) + np.arange(-1, 3)
        s = np.arange(24.0).reshape(4, 2, 3) / 24
        out = evaluate(np.arange(4), b, s, v, w, np.random.default_rng(1))
        self.assertAlmostEqual(out["simple"]["range_first"]["delta"], -0.125)
        self.assertAlmostEqual(
            out["path"]["inner"], np.sum((v[:2].T @ w[:2]) * (v[2:].T @ w[2:])) / 4
        )
        self.assertFalse(out["candidate"])

    def test_reverse(self):
        v = np.array([9, 10, 12, 11, 10, 7, 8, 10, 14])
        o, c = v[:-1], v[1:]
        q = np.column_stack(
            [np.arange(len(o)), o, np.maximum(o, c), np.minimum(o, c), c]
        )
        np.testing.assert_allclose(
            response(q), -response(change(q, cuts(q))), atol=1e-13
        )
