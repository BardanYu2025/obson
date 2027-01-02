import unittest
import numpy as np
from paired import (
    coords,
    reflected,
    H,
    masks,
    norm,
    moments,
    outer,
    scores,
    estimate,
    subspace,
)
from check import stats, calc, vote, reference, audit
from toy import demonstration, world, exact, prices, setup, encode, decode, direct
from windows import episodes


def sample(length=72, n=18):
    rng = np.random.default_rng(14)
    s = rng.integers(-3, 4, (n, 2, length))
    c = 10000 + s.cumsum(-1)
    o = c - s
    return np.stack([o, np.maximum(o, c) + 2, np.minimum(o, c) - 1, c], axis=-1)


class Test(unittest.TestCase):
    def test_mechanism(self):
        for seed in (873, 874):
            r = demonstration(seed)
            self.assertAlmostEqual(r["excess"] / r["rank_one_bound"], 4)

    def test_marginal(self):
        x = world(873)[0]
        m = exact(x)
        # All independent pairings. No nuisance-only residual should remain.
        y, z = np.indices((len(x[0]),) * 2).reshape(2, -1)
        a, b, c, d = x
        p = outer(a[y], b[z])
        q = outer(c[y], d[z])
        real = (p.T @ q + q.T @ p) / (2 * len(p))
        np.testing.assert_allclose(real, m["cross"], atol=1e-10)
        u = m["observed"] - m["cross"]
        self.assertAlmostEqual(np.linalg.eigvalsh(u)[-1], 1 / 400)

    def test_rotation(self):
        x = world(873)[0]
        v = prices(x, 4, 0, 312)
        w = norm(np.arange(1.0, 26)[None])[0]
        for i in (0, 1):
            f = setup(4, 0, i)
            r = encode(v, w, f)
            self.assertEqual(r.shape, (len(v), 2049))
            np.testing.assert_allclose(decode(r, w, f), v, atol=1e-9, rtol=0)
            # Independent fixed linear read on the saved record.
            y = outer(x[i * 2], x[i * 2 + 1]) @ w
            b = np.einsum("ijk,bjk->bi", f[2], v)
            np.testing.assert_allclose(
                direct(r), np.linalg.norm(b, axis=1) * y, atol=1e-8
            )
            v0 = np.full_like(v, 123.0)
            np.testing.assert_array_equal(decode(encode(v0, w, f), w, f), v0)
            # At a full quarter turn the deletion really destroys a price coordinate.
            a = v[:1]
            u = x[2 * i][0]
            z = x[2 * i + 1][0]
            k = outer(u, z)
            rr = encode(a, k, f)
            np.testing.assert_allclose(decode(rr, k, f), a, atol=1e-9, rtol=0)

    def test_masks(self):
        for span in (4, 6):
            for h in (0, 1):
                x = sample(12 * span)
                left, right = masks(span, h)
                orig = coords(x, span, h)
                x[:, :, right, :] += np.arange(12)[None, None, :, None] * 15
                a, b, c, d = coords(x, span, h)
                np.testing.assert_array_equal(orig[0], a)
                np.testing.assert_array_equal(orig[1], b)
                x[:, :, np.setdiff1d(np.arange(12 * span), np.r_[left, right])] = 0
                np.testing.assert_array_equal(coords(x, span, h), [a, b, c, d])
                x[:, :, : 6 * span] = x[:, :, : 6 * span] * 3 + 100000
                x[:, :, 6 * span :] = x[:, :, 6 * span :] * 12 - 100
                np.testing.assert_allclose(coords(x, span, h), [a, b, c, d], atol=1e-11)

    def test_reflected(self):
        v = sample()
        s = np.random.default_rng(53).choice([-1, 1], v.shape[:-1])
        np.testing.assert_array_equal(reflected(reflected(v, s), s), v)
        np.testing.assert_allclose(
            coords(reflected(v, -np.ones_like(s)), 6, 0),
            -np.array(coords(v, 6, 0)),
            atol=1e-11,
        )
        self.assertLess(np.max(abs((H.T @ H) - (np.eye(6) - 1 / 6))), 1e-12)

    def test_assignments(self):
        x = coords(sample(), 6, 1)
        m = moments(x)
        dirs, _ = estimate(m, {k: np.zeros_like(a) for k, a in m.items()})
        results = scores(x, dirs)
        for i, (name, w) in enumerate(dirs.items()):
            a, b, c, d = x
            for k in m:
                self.assertAlmostEqual(w @ m[k] @ w, results[k][:, i].mean())
            u = vote(x, w)
            np.testing.assert_array_equal(vote((a, b, c[:, ::-1], d[:, ::-1]), w), -u)
            np.testing.assert_array_equal(vote((a, b, c, c * 0), w), 0)
            p = outer(a, b) @ w
            q = outer(b, a) @ w
            if name in ("ordered", "raw_order", "walk_order"):
                np.testing.assert_allclose(p, -q, atol=1e-14)
            if name == "symmetric":
                np.testing.assert_allclose(p, q, atol=1e-14)
        np.testing.assert_allclose(subspace(True).T @ subspace(False), 0, atol=1e-14)
        vs, _, _ = calc(sample(), 6, dirs, 1, 251)
        self.assertIn("ordered_vs_walk_order", vs)

    def test_slices(self):
        def rows(block):
            v = sample(512, n=32)
            out = []
            for j in range(32):
                for i in range(2):
                    t = 1440 * (28 * block + (j // 4 * 2 + i) % 25) + np.arange(512)
                    out.append(
                        (
                            "p" + str(j % 4),
                            "x" + str(j % 4),
                            (block * 64 + len(out)) * 512,
                            np.column_stack([t, v[j, i]]),
                        )
                    )
            return out

        u = rows(130)
        m, v, h = episodes(u, 4)
        self.assertLessEqual(len(v) * 2, h["candidates"])
        self.assertFalse(
            stats(m, {"test": np.ones(len(m))}, coverage_only=True)["eligible"]
        )
        self.assertFalse(
            stats(m, {"test": np.zeros(len(m))}, coverage_only=True)["stats"]["test"][
                "stable"
            ]
        )
        a = [(p, c, i, np.column_stack([q[:, 0], q[:, 1:] * 2])) for p, c, i, q in u]
        self.assertEqual(episodes(a, 4)[2]["selected"], h["selected"])
        ref, desc = reference(sum([rows(i) for i in range(130, 150)], []))
        self.assertTrue(desc["eligible"])
        res = audit(rows(153), 6, ref, desc, 271)
        self.assertFalse(res["eligible"])
