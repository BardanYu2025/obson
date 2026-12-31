import numpy as np
import torch
from trial import Write, Read, edit, Screen, basic, basis, CONTENT
from role import tables, roles, select, unseen, pick
from market import values
from paths import tape

torch.set_num_threads(1)


def test_exact_histogram():
    x = tape(8, 99)[:, :, 3].numpy()
    p = tables(x)
    for k, c in enumerate(x):
        for j in range(8, 24):
            r = np.sign(c - c[j]).astype(int) + 1
            for side, seg in enumerate([r[:j], r[j + 1 :]]):
                a = np.zeros((3, 3))
                for n, v in enumerate(seg):
                    for u in seg[n + 1 : n + 3]:
                        a[v, u] += 1
                np.testing.assert_allclose(p[k, j - 8, side], a.ravel() / a.sum())


def test_translation():
    x = tape(10, 132).numpy()
    for v in [x + 313, x * 3]:
        np.testing.assert_allclose(tables(x[:, :, 3]), tables(v[:, :, 3]))
        np.testing.assert_allclose(unseen(x), unseen(v))


def test_intervention():
    x, y, z = edit(tape(256, 132)).chunk(3)
    for a in (x, y, z):
        assert (a[:, :, 1] >= a[:, :, [0, 3]].max(-1).values).all()
        assert (a[:, :, 2] <= a[:, :, [0, 3]].min(-1).values).all()
        assert torch.equal(a[:, 12:20], x[:, 12:20])
        assert torch.equal(a.sort(1).values, x.sort(1).values)
        assert torch.equal(a[:, -4:], x[:, -4:])
    p, q, r = (tables(a[:, :, 3].numpy())[:, 7] for a in (x, y, z))
    assert np.array_equal(p, r) and not np.array_equal(p, q)


def test_inverse():
    t = Screen()
    mats = t.joint.matrices()
    h = t.joint.unpack(torch.eye(CONTENT), mats).detach()
    c, x = basic(tape(16, 973), t, mats)
    u, q = basis(h, (c.detach(), x))
    for arm in ("P", "U", "E", "T"):
        w = Write(h, u, q)
        out = w(c, arm)
        assert torch.allclose(c @ u, out @ u, atol=2.0e-5)
        assert torch.allclose(c, w.inverse(out, arm), atol=2.0e-5)
        assert (torch.equal(out, c)) == (arm == "P")
        r = Read(h)
        val = r(out)
        assert val.shape == (16, 16, 2, 9)
        assert torch.allclose(val.sum(-1), torch.ones_like(val[..., 0]))
        opt = torch.autograd.grad(val[..., 4].sum(), w.out.weight)[0]
        assert (opt.norm() > 0) == (arm != "P")


def test_swap():
    v = values(np.concatenate([tape(16, i + 34).numpy() for i in range(16)], 1))
    assert v["movement"].mean() > 0
    assert (v["truth"][:, :2] >= v["known"][:, :2] - 1e-8).all()


def test_constant_and_sign():
    x = tape(8, 311).numpy()
    a = tables(x[:, :, 3])
    np.testing.assert_allclose(roles(a), roles(tables(-x[:, :, 3])), atol=1e-14)
    assert np.array_equal(pick(roles(a)), pick(roles(tables(-x[:, :, 3]))))
    p = pick(np.ones((32, 2, 16)))
    np.testing.assert_allclose(p.sum(-1), 2.0)
    z = roles(tables(np.ones((8, 32))))
    assert not z.any() and not select(z, z).any()


def test_uniform():
    t = Screen()
    mats = t.joint.matrices()
    h = t.joint.unpack(torch.eye(CONTENT), mats).detach()
    c, x = basic(tape(16, 998), t, mats)
    w = Write(h, *basis(h, (c.detach(), x)))
    e = w(c, "E")
    assert not torch.allclose(e, w(c, "T"))
    with torch.no_grad():
        w.edge[-1].weight[0].zero_()
    torch.testing.assert_close(e, w(c, "T"))
