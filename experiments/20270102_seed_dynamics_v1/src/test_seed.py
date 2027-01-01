"""Synthetic round trips, no market inputs."""

import unittest
import numpy as np
from evolve import (
    L,
    M,
    K,
    HEAD,
    ROOT,
    ages,
    address,
    arms,
    compress,
    expand,
    history,
    prepare,
    split,
    table,
    unzig,
    zig,
)
from study import controls, panel


def sample(w=512, n=10):
    r = np.random.default_rng(3104)
    t = np.tile(np.arange(w), (n, 1))
    t[:, w // 2 :] += 24
    o = r.integers(10**6, 10**6 + 32, size=t.shape)
    c = o + r.integers(-8, 9, size=t.shape)
    h = np.maximum(c, o) + r.integers(0, 9, size=t.shape)
    low = np.minimum(c, o) - r.integers(0, 8, size=t.shape)
    x = np.stack([o, h, low, c], -1)
    x[0] = 50
    x[1] *= 4000
    x[2, w // 2, 1] = (1 << 59) + 4
    x[3, -1, 1] += 65535
    x[4, 0, 1] += 100
    return x, t


class TestRollout(unittest.TestCase):
    def test_lattice(self):
        a = np.arange(-100000, 100000, 7)
        np.testing.assert_array_equal(unzig(zig(a)), a)
        x, t = sample(64)
        y = prepare(x, t)
        self.assertEqual(y.symbols[4, 0, 2], 15)
        for w in (1, 4, 31, 62):
            u = prepare(x[:, :w], t[:, :w])
            np.testing.assert_array_equal(y.symbols[:, :w], u.symbols)
            np.testing.assert_array_equal(y.reset[:, :w], u.reset)

    def test_shared(self):
        for w in (1, 9, 512):
            x, t = sample(w)
            tape = prepare(x, t)
            for arm in arms():
                lag, mode = split(arm)
                b = table(history(tape, lag), mode)
                codes = compress(tape, b, arm)
                np.testing.assert_array_equal(expand(codes[::-1], b, arm), x[::-1])
                if w < 16:
                    self.assertEqual(
                        compress(prepare(x[1:2], t[1:2]), b, arm)[0], codes[1]
                    )
                    np.testing.assert_array_equal(expand([codes[2]], b, arm)[0], x[2])
                self.assertTrue(np.all(np.diff(b.astype(int), axis=-1) > 0))
                self.assertTrue((b[:, :, -1] == M).all())

    def test_archive(self):
        tape = prepare(*sample(13))
        b = table(history(tape, "near"), "ordered")
        r = compress(tape, b, "near_ordered")[1]
        for bad in (
            r[:-2],
            r + b"12",
            HEAD.pack(512, 0, 123, L) + bytes(64),
            HEAD.pack(2, 0, 1, 0) + bytes([128]),
        ):
            with self.assertRaises(ValueError):
                expand([bad], b, "near_ordered")

    def test_order(self):
        y = prepare(*sample(80))
        u = history(y, "near")
        self.assertEqual(u[1, :4096].sum(), 10 * (80 - 6))
        self.assertTrue((u[:, ROOT].sum(-1) == 800).all())
        a = ages(y.reset)
        self.assertTrue(
            (address(y.symbols, a[:, 40], 40, "near_ordered") == ROOT).all()
        )
        idx = address(y.symbols, a[:, 43], 43, "near_ordered")
        self.assertTrue(
            (
                idx
                == y.symbols[:, 42].astype(int) * 256
                + y.symbols[:, 41] * 16
                + y.symbols[:, 40]
            ).all()
        )
        far = address(y.symbols, a[:, 43], 43, "far_ordered")
        self.assertTrue((far == y.symbols[:, 42].astype(int) + 4096).all())
        bag = table(u, "bag")[:, :4096].reshape(4, K, K, K, 17)
        self.assertTrue(np.array_equal(bag, bag.swapaxes(2, 3)))
        act = table(u, "activity")
        self.assertTrue(np.array_equal(act[:2, 4097:4111:2], act[:2, 4098:4111:2]))
        self.assertTrue(np.array_equal(act[2:], table(u, "last")[2:]))

    def test_controls(self):
        controls()

    def test_full_stats(self):
        x, t = sample()
        tape = prepare(x, t)
        b = {a: table(history(tape, split(a)[0]), split(a)[1]) for a in arms()}
        rows = [
            ("q", "q1", i, np.column_stack((tt, xx)))
            for i, (tt, xx) in enumerate(zip(t, x))
        ]
        row = panel("test", rows, b)
        self.assertFalse(row["supported"])
        self.assertEqual(row["bars"], 5120)
        self.assertFalse(any(v["stable"] for v in row["paired"].values()))


if __name__ == "__main__":
    unittest.main()
