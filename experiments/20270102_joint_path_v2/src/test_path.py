import unittest
import numpy as np
from itertools import product
from contrast import (
    word_groups,
    code,
    word,
    odds_null,
    energy,
    distance,
    paths,
    representations,
    evaluate,
)
from check import quartets, panel, exclusive
from witness import controls


class Check(unittest.TestCase):
    def test_cross_closure(self):
        x = 1440 * np.array([12, 15, 15, 10, 20, 25, 29, 13, 0])
        half, ok, n = exclusive(np.array([0, 0, 1, 2, 3, 4, 4, 5, 6]), x, x + 47)
        self.assertEqual(n, 8)
        np.testing.assert_array_equal(ok, [2, 3, 4, 8])
        np.testing.assert_array_equal(half[ok], [1, 0, 1, 0])

    def test_witness(self):
        z = controls()
        self.assertAlmostEqual(z["copy"][0], 2 - np.sqrt(2))
        self.assertEqual(z["copy"][1], 0)
        self.assertGreater(z["triple"][1], 0)

    def test_noisy_splice(self):
        a = np.array(list(product((-1.0, 1.0), repeat=4)))
        # All pairs of independent noise components appear equally often.
        cells = np.array([[-1.0, -1.0], [-1, 1], [1, -1], [1, 1]])
        x = np.tile(cells, (len(a), 1, 1))
        x[:, 0] += a[:, :2]
        x[:, 1] += a[:, 2:]
        x[:, 2] += a[:, :2]
        x[:, 3] += a[:, 2:]
        self.assertAlmostEqual(energy(x, x, True).mean(), 0)
        self.assertGreater(energy(x, x, False).mean(), 0)
        self.assertTrue(
            np.allclose(distance(a, a), np.linalg.norm(a[:, None] - a, axis=-1))
        )

    def test_odds(self):
        rng = np.random.default_rng(97)
        table = rng.integers(1, 200, (4, 81))
        g = word_groups()
        for group in g.values():
            fit = odds_null(table, group)
            np.testing.assert_allclose(fit[0] + fit[1], table[0] + table[1])
            np.testing.assert_allclose(fit[2] + fit[0], table[2] + table[0])
            for i in np.unique(group):
                ix = group == i
                np.testing.assert_allclose(fit[:, ix].sum(1), table[:, ix].sum(1))
            np.testing.assert_allclose(odds_null(fit, group), fit)
        self.assertEqual(len(np.unique(g["ends"])), 54)
        self.assertEqual(len(np.unique(g["bag"])), 15)
        # Extreme sparse histogram after the fixed +1 smoothing
        h = np.ones((4, 81))
        h[0, 0] += 1800
        for j in g.values():
            odds_null(h, j)

    def test_words(self):
        v = np.array(
            [
                [100, 102, 99, 101],
                [101, 101, 101, 101],
                [101, 101, 99, 99],
                [99, 102, 99, 101],
            ]
        )
        z = word(v[None])
        np.testing.assert_array_equal(z, [[1, 0, -1, 1]])
        self.assertEqual(int(code(z)[0]), 65)
        np.testing.assert_allclose(paths(v[None]), paths((v * 7)[None]))
        w = np.tile(v, (3, 4, 1, 1))
        x = representations(w)
        w[:, :, [0, 3]] *= 3
        y = representations(w)
        for key in ["inner", "mid_sign"]:
            np.testing.assert_array_equal(x[key], y[key])

    def test_pairing(self):
        # One 512-min parent per quadrant in each half. Every true Y is changed,
        # keeping the visible records untouched.
        rows = []
        for i in range(8):
            c = np.arange(512) + 40 * 40320 + (i // 4) * 22000 + (i % 4) * 600
            s, t = divmod(i % 4, 2)
            signs = np.tile(
                np.repeat([1, 2 * s - 1, 2 * s - 1, 1, 2 * t - 1, 2 * t - 1], 4), 22
            )[:512]
            prices = np.stack(
                (c, c * 0 + 100, c * 0 + 102, c * 0 + 98, 100 + signs), axis=-1
            )
            rows.append(("p", "f", i * 512, prices))
        a, y, f = quartets(rows, 4)
        self.assertTrue(len(a) > 0)
        for _, _, _, v in rows:
            j = np.arange(512) % 24
            v[(j >= 12) & (j < 16), 1:] += 5
        b, x, g = quartets(rows, 4)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(f["selected"], g["selected"])
        self.assertNotEqual(f["hidden"], g["hidden"])
        np.testing.assert_array_equal(y + 5, x)
        for val in evaluate(y, x).values():
            self.assertTrue(np.isfinite(val).all())
        b[0, 2] = 7
        out = panel(a, y, b, x)
        self.assertEqual(out["unsupported"], [7])
        self.assertFalse(out["support"])

    def test_exact_signed_distance(self):
        x = np.random.default_rng(2).normal(size=(6, 4, 8))
        y = x[::-1] + 0.3
        for joined in (False, True):

            def signed(q):
                if joined:
                    return q[[0, 1]] + q[[3, 2]], np.array([1.0, -1.0])
                return q, np.array([0.5, -0.5, -0.5, 0.5])

            def pair(left, r):
                u, c = signed(left)
                v, _ = signed(r)
                return -0.5 * c @ np.linalg.norm(u[:, None] - v, axis=-1) @ c

            ref = [np.mean([pair(left, r) for left in x]) for r in y]
            np.testing.assert_allclose(energy(x, y, joined), ref, atol=1e-12)
