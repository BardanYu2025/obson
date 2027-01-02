import unittest
import torch
import numpy as np
import attention as at
import codec as cd
import market as mk


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(20270)

    def test_affinities(self):
        for name in ("mirror", "hidden"):
            p = at.partners(name)
            np.testing.assert_array_equal(p[p], np.arange(16))
            self.assertFalse((p == np.arange(16)).any())
            w = at.oracle(name)
            n = np.zeros((1, 16, 2), np.int64)
            n[0, p[1], 1] = 4
            self.assertEqual(int(cd.advance(n, np.array([1]), w)[0]), 683)
            self.assertEqual(int(cd.advance(n, np.array([p[1]]), w)[0]), 3413)
            self.assertEqual(
                int(cd.advance(n, np.array([p[2] if p[2] != 1 else 2]), w)[0]), 2048
            )
        self.assertFalse(np.array_equal(at.partners("mirror"), at.partners("hidden")))

    def test_prefix(self):
        x = at.generate(self.rng, 7, 51, "hidden")
        q, y, h = at.state(torch.from_numpy(x))
        self.assertEqual(h[:, 0].sum().item(), 0)
        self.assertTrue((h.sum((2, 3)) == torch.arange(50)).all())
        initials = []
        for a in at.ARMS:
            torch.manual_seed(1536)
            m = at.Attention(a)
            initials.append(at.digest_model(m))
            p = m(q, h)
            future = x.copy()
            future[:, 19:] ^= 15
            q1, _, h1 = at.state(torch.from_numpy(future))
            torch.testing.assert_close(m(q1, h1)[:, :19], p[:, :19], rtol=0, atol=0)
            with torch.no_grad():
                np.testing.assert_allclose(
                    p, cd.probs(x, m.compact())[:, 1:] / 4096, rtol=0, atol=0.001
                )
            at.loss(p, y).backward()
            for t in m.parameters():
                self.assertTrue(torch.isfinite(t.grad).all())
        self.assertEqual(len(set(initials)), 1)

    def test_complete(self):
        for t in (1, 2, 31, 512):
            a = np.arange(12) + 45000
            b = np.arange(12) + 1
            x = at.generate(self.rng, len(a), t, "null")
            ex = np.zeros_like(x)
            ex[:, 0] = 64
            bars = cd.compose(x, a, b, ex)
            r, v = cd.parse(bars, a, b)
            np.testing.assert_array_equal(r, x)
            np.testing.assert_array_equal(v, ex)
            for w in (
                at.oracle("mirror"),
                at.oracle("fair"),
                at.Attention("signed").compact(),
            ):
                d = cd.serialize(w)
                encoded, _, raw = cd.encode(bars, a, b, d)
                self.assertEqual(int(raw[0]), 16 + (4 * t + 7) // 8)
                np.testing.assert_array_equal(cd.decode(encoded[::-1], d)[::-1], bars)
                np.testing.assert_array_equal(cd.decode(encoded[-1:], d)[0], bars[-1])
                with self.assertRaises(ValueError):
                    cd.decode([encoded[0][:-2]], d)

    def test_market(self):
        p = np.full(36, 0.5)
        k = np.array([[0, 32, 32], [0, 32, 32]])
        y = np.array([[True, False, True], [True, False, False]])
        valid = np.ones_like(y)
        valid[:, -1] = False
        d, h, c = mk.roll((k, y, valid), p)
        self.assertEqual(h.sum(), 2)
        self.assertEqual(d.sum(), 4)
        self.assertTrue((c["fixed"] == 2).all())
        np.testing.assert_allclose(c["own"], 2)
        self.assertTrue((c["opposite"] < c["own"]).all())
        self.assertTrue((c["same"] > c["own"]).all())
        valid[:] = True
        for v in mk.roll((k, y, valid), p)[2].values():
            self.assertTrue((v <= 4).all())
        z = np.array(
            [
                [
                    [0, 10, 12, 10, 11],
                    [1, 11, 11, 10, 10],
                    [2, 10, 10, 10, 10],
                    [4, 11, 11, 10, 10],
                    [5, 11, 11, 10, 10],
                    [6, 11, 12, 11, 12],
                ]
            ]
        )
        np.testing.assert_array_equal(mk.trials(z)[2], [[False, False, False, True]])
