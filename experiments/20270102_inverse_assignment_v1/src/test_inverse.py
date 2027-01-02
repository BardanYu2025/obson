import unittest
import numpy as np
from itertools import permutations
from geometry import (
    projector,
    parts,
    apply,
    references,
    evaluate,
    shared,
    gain,
    geometry_scores,
)
from windows import grid, matched
from identity import controls, worlds
from check import early, assess


class Test(unittest.TestCase):
    def test_hidden(self):
        self.assertEqual(len(controls()), 4)

    def test_pair(self):
        x, y = worlds(5)
        s = np.full(len(x), 2)
        f = parts(x, y, s)
        r = references(f)
        for swapx, swapy, sign in [
            (False, True, -1),
            (True, False, -1),
            (True, True, 1),
        ]:
            g = parts(x[:, ::-1] if swapx else x, y[:, ::-1] if swapy else y, s)
            np.testing.assert_allclose(
                evaluate(r[-1], g[-1]), sign * evaluate(r[-1], f[-1])
            )
        q = parts(x, np.repeat(y[:, :1], 2, axis=1), s)
        self.assertEqual(apply(r, q)["win"].mean(), 0.5)
        self.assertEqual(apply(r, q)["all"].mean(), 0)

    def test_projection(self):
        for n in (3, 5):
            p = projector(n)
            z = np.indices((3,) * n).reshape(n, -1).T
            v = np.random.default_rng(41).normal(size=(len(z), 2))
            # Independently average over the full permutation group.
            bag = np.mean(
                [
                    v[z[:, idx] @ (3 ** np.arange(n - 1, -1, -1))]
                    for idx in permutations(range(n))
                ],
                axis=0,
            )

            def location(a):
                means = np.stack(
                    [a[z[:, j] == k].mean(0) for j in range(n) for k in range(3)]
                ).reshape(n, 3, 2)
                return means[np.arange(n)[None, :], z].sum(1) - (n - 1) * a.mean(0)

            np.testing.assert_allclose(p @ v, v - bag - location(v - bag), atol=1e-11)

    def test_geometry(self):
        x, y = worlds(5)
        for other, expected in ((y, True), (y[:, ::-1], False)):
            f = parts(x, other, np.full(len(x), 2))
            ref = references(f)
            scores = geometry_scores(ref, f)
            self.assertGreater(apply(ref, f)["extra"].mean(), 0.01)
            self.assertEqual(bool(scores["shared_order"].mean() > 0.01), expected)
        m = np.random.default_rng(8).normal(size=(32, 32))
        w = shared(m)
        self.assertGreater(np.linalg.eigvalsh(w).min(), -1e-10)
        self.assertAlmostEqual(float(np.sum((m - w) * w)), 0, places=9)

    def test_references(self):
        rng = np.random.default_rng(7)
        x, y = worlds(15)
        y = y[rng.permutation(len(y))]
        f = parts(x, y, np.full(len(x), 2))
        ref = references(f)
        for k, mat in zip(
            ("simple", "position_add", "extra"), (ref[0], ref[2], ref[5])
        ):
            self.assertGreaterEqual(
                apply(ref, f)[k].mean() + 1e-12, 2 * (mat**2).sum() / np.log(2)
            )
        raw = rng.normal(size=81)
        np.testing.assert_allclose(gain(raw), np.log2(2 / (1 + np.exp(-raw))))

    def test_inner_exclusion(self):
        x, y = worlds(15)
        f = parts(x, y, np.full(len(x), 2), True)
        for v in (x, y):
            v[:, :, :3] += 30
            v[:, :, -3:] += 70
        g = parts(x, y, np.full(len(x), 2), True)
        for u, v in zip(f, g):
            for a, b in zip(u, v):
                np.testing.assert_array_equal(a, b)

    def test_tape(self):
        rows = []
        for i in range(10):
            t = 1440 * (28 * 10 + i) + np.arange(512)
            v = np.stack([t, *[np.full(len(t), p + i) for p in [100, 102, 98, 100]]], 1)
            rows.append(("X", "X1", i * 512, v))
        k, x, y, sample = matched(rows, 5)
        ref, _ = early((k, x, y), False)
        self.assertEqual(assess(ref, (k, x, y), False)["stats"]["win"]["mean"], 0.5)
        rows[0][3][6::10, 4] += 1
        k1, x1, y1, h = matched(rows, 5)
        self.assertEqual(sample["selected"], h["selected"])
        np.testing.assert_array_equal(x, x1)
        np.testing.assert_array_equal(k, k1)
        self.assertFalse(np.array_equal(y, y1))
        v = rows[0][3].copy()
        v[4:, 0] += 1
        self.assertNotIn(0, grid(v, 5))
