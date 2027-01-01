import unittest
from itertools import product
import numpy as np
from moments import (
    Panel,
    SWAPS,
    Adjust,
    feature,
    unit,
    gradient,
    movement,
    signals,
    controls,
    build,
    cut,
    SPAN,
    summarize,
)


def sample(seed):
    rnd = np.random.default_rng(seed)
    return Panel(
        unit(rnd.normal(size=(84, 128))),
        rnd.normal(size=(84, 128)),
        rnd.normal(size=(84, 5)),
        np.arange(84) // 7,
        np.arange(84) // 7 % 3,
        np.arange(84) // 21,
        {},
    )


def synthetic(mode):
    rows = np.array(list(product([-1.0, 1.0], repeat=4)) * 4)
    a, b, c, d = rows.T
    v = np.zeros((len(a), 128))
    v[:, 4 * 8 + 1] = 5 + a
    v[:, 4 * 16 + 1] = 5 - a
    v[:, 4 * 20 + 1] = 5 + b
    x = unit(v)
    y = np.zeros_like(v)
    z = {"linked": a, "reverse": -a, "independent": c, "scale": d}[mode]
    y[:, 4 * 8 + 1] = 5 + z
    y[:, 4 * 16 + 1] = 5 - z
    if mode == "scale":
        x = unit(v + 3 * (1 + d[:, None]) * np.eye(128)[1])
    nuisance = d[:, None] if mode == "scale" else np.zeros((len(a), 1))
    return Panel(
        x,
        y,
        nuisance,
        np.arange(len(x)) // 16,
        np.arange(len(x)) // 16 % 2,
        np.arange(len(x)) // 32,
        {},
    )


class TestMoments(unittest.TestCase):
    def test_cut(self):
        r = np.column_stack([np.arange(512) + SPAN, np.tile([9, 11, 8, 10], (512, 1))])
        self.assertEqual(cut(r)[0, 0], SPAN + 220)
        x = r.copy()
        x[255:, 0] += 300
        v = cut(x)
        self.assertTrue((np.diff(v[:, 0]) == 1).all())
        x[:, 0] *= 2
        self.assertIsNone(cut(x))

    def test_isolation(self):
        r = np.column_stack([np.arange(512) + SPAN, np.tile([9, 11, 8, 10], (512, 1))])
        s = r.copy()
        s[220:260, 1:] *= 2
        s[225, 2] += 5
        p = build([("a", "test", 0, r), ("a", "test", 512, s)])
        for t in [p.x, p.b]:
            np.testing.assert_array_equal(t[0], t[1])
        self.assertGreater(np.linalg.norm(p.y[0] - p.y[1]), 0)
        for name, ix in SWAPS.items():
            np.testing.assert_array_equal(ix[ix], np.arange(128))
            np.testing.assert_array_equal(ix[:32], np.arange(32))
            np.testing.assert_array_equal(ix[-32:], np.arange(96, 128))
            self.assertTrue(
                np.isfinite(
                    controls(np.ones((1, 32, 4), dtype="int64"), np.array([30]))
                ).all()
            )

    def test_project(self):
        p = sample(1)
        z = Adjust(p, "block")
        np.testing.assert_allclose(z.apply(p.b), 0, atol=1e-10)
        np.testing.assert_allclose(z.apply(z.apply(p.y)), z.apply(p.y), atol=1e-10)
        s = sample(2)
        np.testing.assert_allclose(Adjust(p, "past", s).apply(p.b, s.b), 0, atol=1e-10)

    def test_kernel(self):
        r = sample(3)
        p = sample(4)
        s = signals(r, p)

        def k(a, b):
            return (
                np.linalg.norm(a, axis=1)[:, None]
                + np.linalg.norm(b, axis=1)[None, :]
                - np.linalg.norm(a[:, None] - b[None], axis=2)
            ) / 2

        a = Adjust(p, "block")
        u = Adjust(r, "block").apply(r.x) / len(r.x)
        np.testing.assert_allclose(
            a.apply(s["full"]), a.apply(k(p.y, r.y) @ u), atol=1e-10
        )
        for name, ix in SWAPS.items():
            c = p.y[:, ix]
            d = r.y[:, ix]
            m = (k(p.y, r.y) - k(c, r.y) - k(p.y, d) + k(c, d)) / 4
            np.testing.assert_allclose(s[name], m @ feature(u, name), atol=1e-10)

    def test_meaning(self):
        r = synthetic("linked")
        for key, sign in [("linked", 1), ("reverse", -1), ("independent", 0)]:
            p = synthetic(key)
            for t, value in signals(r, p).items():
                a = Adjust(p, "block")
                score = (a.apply(value) * a.apply(feature(p.x, t))).sum() / len(p.x)
                if sign:
                    self.assertGreater(sign * score, 1e-5)
                else:
                    self.assertAlmostEqual(score, 0)
        p = synthetic("scale")
        t = signals(r, p)["full"]
        self.assertGreater(np.linalg.norm(Adjust(p, "center").apply(t)), 1e-4)
        np.testing.assert_allclose(Adjust(p, "block").apply(t), 0, atol=1e-12)

    def test_symmetric(self):
        p = sample(6)
        ix = SWAPS["eight"]
        p.y = (p.y + p.y[:, ix]) / 2
        np.testing.assert_allclose(signals(sample(8), p)["eight"], 0, atol=1e-10)
        v = p.x + p.x[:, ix]
        np.testing.assert_allclose(feature(v, "eight"), 0, atol=1e-12)

    def test_derivative(self):
        p = sample(4)
        r = sample(7)
        m = np.random.default_rng(2).normal(size=(128, 128))
        m = (m + m.T) / 100
        for mode in ["center", "past", "block"]:
            a = Adjust(p, mode, r)
            t = a.apply(p.y, r.y)
            for key in ["full", *SWAPS]:

                def value(q):
                    def f(x):
                        def run(h):
                            return unit(h + q * (h @ m.T))

                        out = run(x)
                        return (
                            out
                            if key == "full"
                            else 0.5 * (out - run(x[:, SWAPS[key]]))
                        )

                    return (a.apply(f(p.x), f(r.x)) * t).sum() / len(t)

                direct = (value(1e-5) - value(-1e-5)) / 2e-5
                analytic = (gradient(a, t, key) * m).sum()
                self.assertAlmostEqual(direct, analytic, places=8)
                self.assertAlmostEqual(
                    direct,
                    (a.apply(movement(p.x, key, m), movement(r.x, key, m)) * t).sum()
                    / len(t),
                    places=8,
                )

    def test_shift(self):
        p = sample(5)
        vals = (p.x * p.x).sum(1)
        z = summarize(vals, p, p.x, p.x)
        self.assertLess(z["shifts"]["best"], 0.2)
        self.assertEqual(z["block"]["plus"], 4)
        self.assertAlmostEqual(z["product"]["drop"], 1.0)

    def test_bridge(self):
        trials = np.array(list(product([-1, 0, 1], repeat=4)))
        for select in [False, True]:
            v = trials[trials[:, 1] + trials[:, 2] == 0] if select else trials
            for f, expected in [(np.abs, -2 / 9), (lambda x: x, 8 / 27)]:
                x, y, w, z = f(v).T
                self.assertAlmostEqual(
                    np.mean(np.sign(x - w) * np.sign(y - z)), expected if select else 0
                )
