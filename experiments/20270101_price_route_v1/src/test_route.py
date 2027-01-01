"""Synthetic checks of the interval identities, including abstention."""

import unittest
import numpy as np
from route import split, preceding, routed, targets, summary, control


def fields(x):
    w, t, j, r, b, m = split(x)
    a = preceding(j)
    return (
        w,
        targets(len(w), t, r, m, a),
        [routed(len(w), t, r, m, a, g) for g in (np.zeros_like(t), r, b)],
    )


def dense(n, z, k, m):
    y = np.zeros((n, m))
    np.add.at(y, (z[0], z[k]), z[3])
    return y


def check(x):
    # Independent integration on a grid of thirds for integer inputs.
    n = len(x)
    edges = np.arange(3 * int(x[:, 2].min()), 3 * int(x[:, 1].max())) / 3 + 1 / 6
    q = np.zeros((4, n, n + 1))
    s = np.zeros((4, n, 125))
    hits = []
    for p in edges:
        hits.append([i for i, row in enumerate(x) if row[2] < p < row[1]])

    def role(i, p):
        return 4 if i == n else 2 * int(x[i, 0] > p) + int(x[i, 3] > p)

    def band(i, p):
        return int(3 * (p - x[i, 2]) / (x[i, 1] - x[i, 2]))

    def prev(i, j):
        h = hits[j]
        return h[h.index(i) - 1] if h.index(i) > 0 else n

    for j, p in enumerate(edges):
        for t in hits[j]:
            mid = prev(t, j)
            for u in range(4):
                choices = (
                    [j]
                    if mid == n or u == 0
                    else [
                        k
                        for k, v in enumerate(edges)
                        if mid in hits[k]
                        and (
                            u == 1
                            or (u == 2 and role(mid, v) == role(mid, p))
                            or (u == 3 and band(mid, v) == band(mid, p))
                        )
                    ]
                )
                for k in choices:
                    old = prev(mid, k) if mid != n else n
                    q[u, t, old] += 1 / 3 / len(choices)
                    code = 25 * role(t, p) + 5 * role(mid, p) + role(old, edges[k])
                    s[u, t, code] += 1 / 3 / len(choices)
    return q, s


class Price(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(240)

    def bars(self, n):
        y = np.sort(self.g.integers(-3, 4, (n, 4)), 1).astype(float)
        z = y[:, [1, 3, 0, 2]]
        z[1::2] = z[1::2, ::-1][:, [0, 2, 1, 3]]
        return z

    def test_direct(self):
        for n in (1, 2, 4, 5, 12, 17):
            x = self.bars(n)
            w, truth, ys = fields(x)
            q, s = check(x)
            for i, u in enumerate([truth] + ys):
                np.testing.assert_allclose(dense(n, u, 2, n + 1), q[i], atol=1e-11)
                np.testing.assert_allclose(dense(n, u, 1, 125), s[i], atol=1e-11)
            # Aggregate of direct predecessor coverage by range.
            first = np.zeros((n, n))
            for p in np.arange(-3, 3) + 0.5:
                u = np.flatnonzero((x[:, 2] < p) & (p < x[:, 1]))
                first[u[1:], u[:-1]] += 1
            for a in range(n):
                for b in range(a + 1, n + 1):
                    g = x[a:b]
                    covered = sum(
                        np.any((g[:, 2] < p) & (p < g[:, 1]))
                        for p in np.arange(-3, 3) + 0.5
                    )
                    self.assertAlmostEqual(
                        w[a:b].sum() - first[a:b, a:b].sum(), covered
                    )

    def test_bridge(self):
        lo, h, b = [1, 1, 0, 1], [1, 2, 1, 1], [1, 2, 0, 1]
        for i, x in enumerate(
            [np.array([lo, h, b, lo], float), np.array([h, lo, b, lo], float)]
        ):
            w, truth, arms = fields(x)
            for z, a in [
                (truth, np.eye(5)[i]),
                (arms[0], [0.5, 0.5, 0, 0, 0]),
                (arms[1], np.eye(5)[i]),
                (control(x, arms[0], w), np.eye(5)[i]),
            ]:
                np.testing.assert_allclose(dense(4, z, 2, 5)[3], a, atol=1e-12)

    def test_failure_of_coarse_partitions(self):
        # Same bridge role and third on both halves of the occupied sliver.
        x = np.array(
            [[0, 1, 0, 1], [1, 2, 1, 2], [2, 9, 0, 2], [2, 2, 1, 1], [1, 1, 0, 1]],
            float,
        )
        w, truth, arms = fields(x)
        self.assertAlmostEqual(dense(5, truth, 2, 6)[4, 0], 1)
        for z in arms[1:]:
            self.assertLess(dense(5, z, 2, 6)[4, 0], 0.501)

    def test_invariance_and_prefix(self):
        x = self.bars(24)
        for t in (x * 7 + 12, -x[:, [0, 2, 1, 3]]):
            s, h = summary(x), summary(t)
            for k in s:
                if k != "pieces":
                    self.assertAlmostEqual(s[k], h[k], places=10)
        for n in (3, 10, 23):
            a = fields(x)
            b = fields(x[:n])
            for i, j in zip([a[1]] + a[2], [b[1]] + b[2]):
                np.testing.assert_allclose(
                    dense(len(x), i, 1, 125)[:n], dense(n, j, 1, 125), atol=1e-11
                )

    def test_lengths_flat(self):
        self.assertIsNone(summary(np.ones((6, 4))))
        for n in (1, 2, 3, 12, 32, 200, 512):
            x = self.bars(n)
            x[0] = [1, 1, 0, 1]
            s = summary(x)
            self.assertLessEqual(s["pieces"], 5)
            self.assertLessEqual(s["pool_address"], 1 + 1e-12)
            self.assertLessEqual(s["disjoint"], s["pool_address"] + 1e-12)

    def test_telescoping(self):
        a = self.bars(512)
        o, h, low, c = a.T
        for p in np.arange(-3, 3) + 0.5:
            left = (o > p).astype(int)
            right = (c > p).astype(int)
            self.assertEqual(
                sum(right - left) + sum(left[1:] - right[:-1]), right[-1] - left[0]
            )
        w, t, j, r, b, m = split(a)
        np.testing.assert_allclose(
            np.bincount(
                t, weights=m * ((r == 1).astype(int) - (r == 2)), minlength=len(a)
            ),
            c - o,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.bincount(t, weights=m * (r == 0), minlength=len(a)),
            h - np.maximum(o, c),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.bincount(t, weights=m * (r == 3), minlength=len(a)),
            np.minimum(o, c) - low,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
