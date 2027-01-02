import unittest
import numpy as np
from synthetic import blind, information, encode, world, identify
from observation import bound
from order import (
    address,
    restore,
    level,
    cut,
    normalize,
    laws,
    visible,
    code,
    decode,
    ARMS,
    M,
)
from check import panel, contrast_checks


def make(n=70):
    rng = np.random.default_rng(1117)
    v = rng.integers(-7, 8, size=(n, 512, 4))
    v[:, :, 1] = v.max(-1)
    v[:, :, 2] = v.min(-1)
    v[:, :, 2] = np.minimum(v[:, :, 2], v[:, :, 3])
    x = level(v, np.full(n, 80000))
    return x, np.tile(np.arange(512), (n, 1))


class Audit(unittest.TestCase):
    def test_contrast(self):
        contrast_checks()

    def test_law(self):
        for s in (871, 872):
            b = blind(s)
            self.assertEqual(b["rank"], 12)
            self.assertLess(b["adjacent_state_error"], 1.0e-5)
        tr, x, _ = world(52)
        r = identify(tr)
        with self.assertRaises(ValueError):
            encode(x, r)
        self.assertTrue((bound(x[:, :64])[0] <= 12).all())

    def test_rank(self):
        x, _ = make()
        self.assertTrue((bound(np.full_like(x[:, :64], 100))[0] == 0).all())
        rng = np.random.default_rng(11)
        noise = rng.normal(0, 3, size=(32, 64, 4)) + 300
        noise[:, :, 1] = noise.max(-1)
        noise[:, :, 2] = noise.min(-1)
        self.assertTrue((bound(noise)[0] > 12).all())

    def test_examples(self):
        self.assertEqual(
            [x["gamma"] for x in information().values()], [-1.0, 0.0, 1.0, 0.0]
        )

    def test_exact_exchange(self):
        rng = np.random.default_rng(13)
        f = rng.integers(-7, 7, size=(100, 5, 16, 4))
        f[0, 3] = f[0, 4]
        z, y, ties = normalize(f)
        self.assertTrue(ties[0])
        np.testing.assert_array_equal(f, restore(z, y))
        alt = restore(f, ~ties)
        t, b, _ = normalize(alt)
        np.testing.assert_array_equal(t, z)
        np.testing.assert_array_equal(visible(t), visible(z))
        self.assertTrue((y[~ties] != b[~ties]).all())

    def test_gaps(self):
        x, t = make(12)
        self.assertIsNotNone(cut(x, t, 16))
        self.assertIsNone(cut(x, t * 2, 1))
        t[:, 256:] += 60
        r, u, y, c = cut(x, t, 16)
        self.assertEqual(c[0], 72)
        self.assertEqual(c[0], len(y) + c[1] + c[2])
        v = np.full_like(x, 60)
        self.assertEqual(len(cut(v, t, 4)[2]), 0)

    def test_entropy(self):
        rng = np.random.default_rng(2)
        p = rng.choice([1, 8, M // 2, M - 1], 20000).astype("<u2")
        y = rng.random(20000) < 0.5
        buf = code(y, p)
        np.testing.assert_array_equal(decode(buf, p), y)
        with self.assertRaises(ValueError):
            decode(b"\0\0" + buf, p)
        with self.assertRaises(ValueError):
            decode(b"", p)

    def test_swap(self):
        x, t = make()
        _, u, y, _ = cut(x, t, 4)
        book = laws(u, y)
        v = u[:, [0, 1, 2, 4, 3, 6, 5]]
        a, b = address(u), address(v)
        for k in ("base", "activity", "pair", "pooled"):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(
            book["joint"][a["joint"]], book["swap"][b["swap"]]
        )
        for k in ARMS:
            self.assertTrue(np.all((book[k] > 0) & (book[k] < M)))
        rows = [
            ("p", "c", j, np.column_stack([ts, z]))
            for j, (z, ts) in enumerate(zip(x, t))
        ]
        m = panel(rows, 4, book)
        self.assertFalse(m["support"])
        self.assertFalse(m["primary"])
        self.assertAlmostEqual(m["results"]["fair"]["bits"], len(y))


if __name__ == "__main__":
    unittest.main()
