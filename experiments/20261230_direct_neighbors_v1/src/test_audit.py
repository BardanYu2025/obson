import numpy as np
import torch
import neighbors as n
import identity_test as s


def demo():
    rng = np.random.default_rng(22)
    c = rng.normal(size=(6, 512)).cumsum(1)
    o = np.column_stack((np.zeros(len(c)), c[:, :-1]))
    return np.stack([o, np.maximum(o, c) + 0.1, np.minimum(o, c) - 0.2, c], axis=2)


def test_disjoint():
    for w in n.WIDTHS:
        a = demo()
        d = n.views(a, w)
        b = a.copy().reshape(6, -1, w, 4)
        b[:, :, w // 4 : 3 * w // 4] += 1234
        r = n.views(b.reshape(a.shape), w)
        for k in r:
            np.testing.assert_array_equal(d[k], r[k])


def test_mirror():
    a = demo()
    b = n.mirror_null(a, np.random.default_rng(1))
    assert (b[:, :, 1] >= b[:, :, 3]).all() and (b[:, :, 2] <= b[:, :, 3]).all()
    np.testing.assert_allclose(b[:, :, 1] - b[:, :, 2], a[:, :, 1] - a[:, :, 2])
    np.testing.assert_allclose(
        abs(np.diff(b[:, :, 3])), abs(np.diff(a[:, :, 3])), atol=1e-11
    )


def test_direction():
    for w in n.WIDTHS:
        a = demo()
        b = a.copy().reshape(6, -1, w, 4)
        b[:, :, -w // 4 :] *= -1
        x, y = n.views(a, w), n.views(b.reshape(a.shape), w)
        for k in ["level", "move", "shifted", "signs"]:
            np.testing.assert_array_equal(x[k], -y[k])
        np.testing.assert_array_equal(x["activity"], y["activity"])


def test_ties():
    assert n.winners(np.array([[1, 1, 0], [1, 0, 1 - 1e-13], [0, 2, 1]])).tolist() == [
        -1,
        -1,
        1,
    ]
    assert not n.views(np.ones((1, 512, 4)), 8)["move"].any()


def test_order_address():
    d = {"873-A": np.array([[1, 2, 3], [1, 1, 1], [2, 0, 1]], float)}
    d["874-A"] = d["873-A"][:, ::-1]
    d["873-B"] = d["873-A"]
    r = n.old_ranks(d, np.zeros(3, int), np.array([True] * 3))
    a = r["all"]["arms"]["873-A"]
    assert a["tied"] == 1 and a["comparisons"]["874-A"]["same"] == 0


def test_rotation_independent():
    g = torch.Generator().manual_seed(51)
    z = s.rand(g, 13, 20)
    w = s.rand(g, 20, 4)
    t = s.transform(z, w)
    torch.testing.assert_close(s.inverse(t, w), z)
    q = torch.linalg.qr(s.rand(g, 20, 20))[0]
    torch.testing.assert_close(s.transform(z @ q, q.T @ w), t @ q)


def test_surface_preserves_everything_else():
    g = torch.Generator().manual_seed(40)
    frame = torch.linalg.qr(s.rand(g, 40, 20))[0]
    v = s.signal(g, 32, True)
    a, b = s.surface(g, frame, v, s.normalize(s.rand(g, 32, 16)))
    torch.testing.assert_close(
        (a - b).double() / 2, v @ frame[:, :4].T, rtol=1e-6, atol=1e-6
    )
    assert ((v != 0).sum(-1) == 2).all()


def test_bound():
    g = torch.Generator().manual_seed(39)
    w = s.rand(g, 20, 4)
    x = s.rand(g, 60, 20)
    r = s.transform(x, w).norm(dim=1) / x.norm(dim=1)
    assert r.min() >= 1 and r.max() <= 1 + torch.linalg.matrix_norm(w, 2) ** 2
