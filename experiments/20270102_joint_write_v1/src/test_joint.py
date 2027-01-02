import unittest
import numpy as np
import torch
from write import (
    Writer,
    ARMS,
    export,
    reload,
    fingerprint,
    quotes,
    price_input,
    bits,
    ANCHOR,
)
from readback import rectangle, save_read, geometry, strip
import market


class Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(457)

    def test_all_prices_and_no_other_record(self):
        for arm in ARMS:
            x = rectangle(self.rng, 5, True)
            m = Writer(arm)
            net = reload(arm, export(m))
            with torch.no_grad():
                z, e = save_read(net, x)
                self.assertEqual(e["fp32"]["missed"], 0)
                torch.testing.assert_close(z[:1], net(price_input(x[:1])))
                torch.testing.assert_close(
                    net.decode(z[:1]), price_input(x[:1]), atol=1e-4, rtol=1e-5
                )
                _, d = strip(net, z, x)
                self.assertLess(d["input_identity_worst"], 1e-4)

    def test_additive_identity(self):
        m = Writer("sum")
        p = rectangle(self.rng, 16)
        x = price_input(p)
        with torch.no_grad():
            z = m(x)
            a = z.reshape(16, 4, -1)
            self.assertLess(
                float((a[:, 0] + a[:, 3] - a[:, 1] - a[:, 2]).abs().max()), 1e-5
            )
            self.assertEqual(geometry(z, z)["all_four"], 0.0)
            for k in (4, 5, 6, 7, 12, 13, 14, 15):
                self.assertTrue(np.all(p[::4, k] == p[3::4, k]))

    def test_fit(self):
        x, y, _ = quotes(self.rng, 16)
        ids = set()
        for name in ARMS:
            torch.manual_seed(45)
            m = Writer(name)
            ids.add(fingerprint(m))
            a = price_input(x)
            n = bits(m(a), torch.tensor(y))
            n.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertEqual(len(ids), 1)

    def test_market_seam(self):
        x, y, _ = quotes(self.rng, 28)
        pref = np.full((28, 2, 4), ANCHOR)
        pref[:, :, 0] -= 1
        full = np.zeros((28, 18, 5), int)
        full[:, :, 0] = np.arange(504).reshape(28, 18)
        full[:, :, 1:] = np.concatenate([pref, x], 1)
        k, a, v = market.index(full)
        full[:, 0, 1] += 2
        j, b, w = market.index(full)
        self.assertTrue(v.any())
        self.assertTrue(np.all(a != b))
        np.testing.assert_array_equal(k, j)
        np.testing.assert_array_equal(w, v)
        full[:, 8, 0] += 1
        self.assertFalse(market.index(full)[-1].any())

    def test_count_algebra(self):
        h = np.ones((54, 2, 2, 2))
        h[:, 0, 0, 1] = h[:, 1, 1, 1] = 21
        h[:, 1, 0, 0] = h[:, 0, 1, 0] = 21
        np.testing.assert_allclose(market.additive(h), 11, atol=1e-8)
        h = self.rng.integers(1, 20000, (54, 2, 2, 2)).astype(float)
        z = market.additive(h)
        p = market.smooth(z)
        s = np.log(p / (1 - p))
        np.testing.assert_allclose(
            s[:, 0, 0] + s[:, 1, 1], s[:, 1, 0] + s[:, 0, 1], atol=1e-7
        )
