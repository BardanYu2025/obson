from itertools import product
import unittest
import numpy as np
from observe import bounds, identify, matched, scores, triples


def frame(n):
    return np.column_stack([np.arange(n), np.tile([5, 7, 4, 6], (n, 1))])


class TestObservation(unittest.TestCase):
    def test_harmonic(self):
        def prices(u, v, k):
            j = np.arange(4 * k + 1)
            return 100 + np.take([u, v, -u, -v], j % 4)

        def ohlc(p):
            a = np.lib.stride_tricks.sliding_window_view(p, 5)[::4]
            return np.stack([a[:, 0], a.max(1), a.min(1), a[:, -1]], 1)

        a, b = prices(1, 3, 512), prices(1, -3, 512)
        np.testing.assert_array_equal(ohlc(a), ohlc(b))
        self.assertNotEqual(a[1], b[1])
        for v in (-2, 0, 1, 2):
            np.testing.assert_array_equal(
                ohlc(prices(3, v, 512)), ohlc(prices(3, 0, 512))
            )
        smooth = np.array([[1, 0], [0, 1], [0, -1], [1, 0]])
        self.assertEqual(np.linalg.matrix_rank(smooth), 2)
        for laps in (1, 2, 3):
            t = np.linspace(0, 2 * np.pi * laps, 1201)
            x = 100 + 3 * np.sin(t)
            np.testing.assert_allclose(
                [x[0], x.max(), x.min(), x[-1]], [100, 103, 97, 100], rtol=0, atol=1e-12
            )

    def test_known_dynamics(self):
        A = np.array([[0, 1], [-0.5, 0.75]])
        x = np.array([1.0, 3.0])
        y = np.array([(np.linalg.matrix_power(A, i) @ x)[0] for i in range(5)])
        np.testing.assert_allclose(y[:2], x)
        delays = np.lib.stride_tricks.sliding_window_view(y, 2)
        np.testing.assert_allclose(
            np.linalg.lstsq(delays[:-1], delays[1:], rcond=None)[0].T, A, atol=1e-12
        )
        self.assertEqual(np.linalg.matrix_rank(np.ones((2, 2))), 1)

    def test_exact_set(self):
        # Exhaust all maxima summaries for 3^5 paths. Each column checked separately.
        for specs in (
            [(2, [True] * 4)],
            [(3, [True] * 3)],
            [(2, [True, False, True, False]), (3, [False, False, True])],
        ):
            body = np.array([0, 0, 1, 0, 1])
            paths = np.array(
                [p for p in product(range(3), repeat=5) if (p >= body).all()]
            )
            known = np.column_stack(
                [
                    paths[:, j : j + w].max(1)
                    for w, mask in specs
                    for j, keep in enumerate(mask)
                    if keep
                ]
            )
            for k in np.unique(known, axis=0):
                feasible = paths[(known == k).all(1)]
                lo, hi = bounds(
                    feasible[:1], body[None], [(w, np.array([m])) for w, m in specs]
                )
                np.testing.assert_array_equal(lo[0], feasible.min(0))
                np.testing.assert_array_equal(hi[0], feasible.max(0))

    def test_continuity(self):
        a = frame(510)
        a[60:, 0] += 10
        self.assertEqual(identify(a[None])["both"]["n"], 510 - 2 * 28)
        a[4:, 0] += 5
        self.assertEqual(len(triples(a[None])), 169)

    def test_envelope(self):
        a = frame(510)
        out = identify(a[None])
        self.assertEqual(out["rolling5"]["joint"], 0)
        a[:, 1:] = [5, 6, 5, 6]
        a[215, 2] = 9
        out = identify(a[None])
        self.assertEqual(out["rolling5"]["joint"], 482)
        self.assertEqual(out["rolling5"]["joint_with_wick"], 1)
        self.assertEqual(out["fixed5"]["joint"], 477)

    def test_reflection(self):
        a = frame(510)
        a[:, 2] += np.arange(510) % 9
        a[:, 3] -= np.arange(510) % 3
        b = a.copy()
        b[:, 1:] = 20 - a[:, [1, 3, 2, 4]]
        left, right = identify(a[None]), identify(b[None])
        for k in left:
            self.assertEqual(left[k]["high"], right[k]["low"])
            self.assertEqual(left[k]["low"], right[k]["high"])
            self.assertEqual(left[k]["joint"], right[k]["joint"])

    def test_pairs(self):
        x = np.stack([frame(3) for _ in range(8)])
        x[:, :, 0] += np.array([0, 3, 8, 1440, 1443, 2880, 4320, 5760])[:, None]
        x[6, 1, 2] = 10
        x[7, :, 0] += 15
        i, j = matched(x, True)
        self.assertEqual((list(i), list(j)), ([0], [3]))
        i, j = matched(x, False)
        self.assertEqual((list(i), list(j)), ([0, 3], [1, 4]))
        x[0, 0, 2] += 2
        x[0, 2, 2] += 1
        a = scores(x, i, j)
        np.testing.assert_array_equal(a["range"], [1, 0])
        np.testing.assert_array_equal(a["body"], [0, 0])
        x[i, 2, 2], x[j, 2, 2] = x[j, 2, 2], x[i, 2, 2]
        np.testing.assert_array_equal(scores(x, i, j)["range"], -a["range"])

    def test_distinct(self):
        x = np.stack([frame(3) for _ in range(5)])
        x[:, 1, 2] += np.arange(5)
        for across in (True, False):
            self.assertEqual(len(matched(x, across)[0]), 0)
