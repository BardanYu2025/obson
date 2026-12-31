import torch
import numpy as np
from trial import fields, margin, pairs, Write, CONTENT, frame_input, loss
from market import support
from challenge import generate, compare


def test_unordered_and_legal():
    for name in ("wick", "turn", "chop", "fixed_turn", "fixed_chop"):
        q, _, _, _ = generate(288, 8, name)
        o, h, l, c = q.unbind(-1)
        assert (h >= torch.maximum(o, c)).all() and (l <= torch.minimum(o, c)).all()
        x = 1e4 * (q / q[:, 0:1, 0:1]).log()
        for width in (1, 4):
            _, v = fields(x, width)
            torch.testing.assert_close(
                v[::2].sum(1), v[1::2].sum(1), atol=1.0e-8, rtol=1.0e-10
            )
            # Verify whole multiset with a random linear combination, not just its sum.
            p = v @ torch.arange(1, 18, dtype=v.dtype).sin()
            torch.testing.assert_close(
                p[::2].sort(1).values, p[1::2].sort(1).values, atol=1.0e-8, rtol=1.0e-10
            )
            if name == "wick":
                assert ((q[::2] != q[1::2]).sum((1, 2)) == 2).all()


def setup_net():
    torch.manual_seed(43)
    c = torch.randn(8, CONTENT)
    u, q = frame_input(torch.randn(CONTENT, 32, 32) * 0.02, c, torch.randn(8, 32, 4))
    return c, Write(c, u, q)


def test_inverse_and_grad():
    c, w = setup_net()
    w.gain.data.fill_(0.5)
    b = w.frame()
    z = w.encode(c, b, "A")
    assert (c - z).abs().max() > 1.0e-4
    torch.testing.assert_close(w.decode(z, b, "A"), c)
    assert w.encode(c, b, "P") is c
    loss(w, w.read(z, b), torch.randn(8, 32, 4), "A", torch.Generator()).backward()
    assert w.combine[0].weight.grad.norm() > 0 and torch.isfinite(w.dirs.grad).all()


def test_matching():
    c, w = setup_net()
    v = w.read(c, w.frame())
    x = torch.randn(8, 32, 4)
    for width in (1, 4):
        i, j = pairs(width)
        assert (j - i >= width).all() and int(j.max()) == 32 - width
        a = margin(w, v, x, width, i, j)
        torch.testing.assert_close(a, margin(w, v, x + 10, width, i, j))
        torch.testing.assert_close(a, margin(w, v, x, width, j, i))
        assert margin(w, v, x[:, :1].expand_as(x), width, i, j).abs().max() == 0
        h, r = fields(x, width)
        u = w.key(h)
        t = w.mark(r)
        score = u @ v.reshape(-1, 8, 12) @ t.transpose(1, 2)
        torch.testing.assert_close(
            a, score[:, i, i] + score[:, j, j] - score[:, i, j] - score[:, j, i]
        )


def test_no_identity():
    assert compare(torch.ones(128, 4))["rate"] == 0.5
    assert (
        compare(torch.tensor([[1.0], [0.0], [1.0], [0.0]]).repeat(32, 1))["rate"] == 1.0
    )
    assert (
        compare(torch.tensor([[1.0], [0.0], [0.0], [1.0]]).repeat(32, 1))["rate"] == 0.0
    )


def test_market_null():
    z = support(np.ones((12, 512, 4)), np.arange(12))
    assert all(k["usable"] == 0 for k in z.values())
