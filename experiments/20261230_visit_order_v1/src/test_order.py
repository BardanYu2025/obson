from itertools import combinations, permutations
import numpy as np
import torch

import order as o
import synthetic as s


def test_full_count_exact():
    a = np.random.default_rng(29).random((2, 3, 7, 8)) < 0.35
    for k in (a, o.pick(a, "first"), o.pick(a, "last")):
        for i in range(2):
            for j in range(3):
                m = k[i, j]
                expected = sum(
                    np.sign((x - u) * (y - v))
                    for (x, y), (u, v) in combinations(np.argwhere(m), 2)
                )
                assert o.agreement(k)[i, j] == expected / max(m.sum(), 1)


def test_contacts_cover_only_designated_half():
    x = np.zeros((1, 512, 4), dtype=int)
    x[0, 258, :] = 1
    x[0, 2, 3] = 1
    hit = o.contacts(x, 0)
    assert hit.shape == (1, 4, 126, 30)
    assert hit[0, 0, 0, 0] and hit[0, 0, 0].sum() == 1 and hit[0, 0, :, 0].sum() == 1
    assert o.contacts(x, 1).all()
    assert not o.agreement(o.contacts(x, 1)).any()
    x[:, 256:258] = 7
    x[:, 252:254:2, 3] = 1
    assert o.contacts(x, 0)[0, 0, :, 0].sum() == 2


def test_clock_and_missing():
    hit = np.array([[[[1, 0, 1], [0, 1, 1], [0, 0, 0], [1, 0, 1]]]], bool)
    vol = np.array([[[0.0, 2.0, 2.0]]])
    p = o.pick(hit, "busy", vol)
    np.testing.assert_array_equal(p[0, 0], [[0, 0, 1], [0, 1, 0], [0, 0, 0], [0, 0, 1]])
    for kind in ("first", "last"):
        assert o.pick(hit, kind).sum() == 3
    assert np.array_equal(
        o.agreement(o.pick(hit[..., ::-1], "first")), -o.agreement(o.pick(hit, "last"))
    )


def test_invariance_and_exchange_average():
    m = np.eye(4, dtype=bool)[None, None]
    assert o.agreement(m).item() == 1.5
    o.audit_flip(o.agreement(m), m, m, o.agreement(o.pick(m, "last")))
    assert (
        sum(o.agreement(m[:, :, :, idx]).item() for idx in permutations(range(4))) == 0
    )
    seq = np.array([1, 2, 3, 1])
    x = (np.arange(1, 4)[:, None] == seq[None, :])[None, None]
    assert o.agreement(x).item() > 0 and o.agreement(x[..., ::-1]).item() < 0
    assert np.array_equal(x.sum(-1), x[..., ::-1].sum(-1))


def test_leakage_and_access():
    x, v = next(o.walks())
    x = x[:12]
    v = v[:12]
    z = o.observe(x, v)
    u = o.observe(x, v[:, ::-1])
    for k in z.keys() - {"busy", "rotated"}:
        np.testing.assert_allclose(z[k], u[k])
    x[:, 1::2] += 300
    x[:, 257::2] += 1000
    a = o.observe(x, v)
    np.testing.assert_array_equal(a["order"], z["order"])
    assert not a["repeat"].any() and z["repeat"].any()


def test_controls_and_blocks():
    y, empty, stress, z = o.pack([next(o.walks())])
    panel = o.judge(y, empty, np.arange(len(stress)), np.ones_like(stress, bool), 515)
    assert panel["groups"] == 32 and panel["effective"] == 32 and z.shape == (192, 4)
    assert panel["scores"]["order"]["scores"]["order"] == 1 - 0.5 * panel["ties"]


def test_sharing_and_inverse():
    g = torch.Generator().manual_seed(988)
    w = s.qr(torch.randn(23, 5, generator=g, dtype=torch.float64))
    x = torch.randn((2, 2, 2, 23), generator=g)
    for gain in (1, 4):
        a = torch.tensor(gain, dtype=torch.float64)
        y = s.mapping(x, w, "gain", gain=a)
        if gain == 1:
            assert torch.equal(y, s.mapping(x, w, "cayley"))
        torch.testing.assert_close(
            y.reshape(-1, 23)[2], s.mapping(x.reshape(-1, 23)[2], w, "gain", gain=a)
        )
        torch.testing.assert_close(
            s.mapping(y, w, "gain", True, a), x, atol=1e-6, rtol=1e-6
        )


def test_gain_bound():
    g = torch.Generator().manual_seed(772)
    q = s.qr(torch.randn(s.SIZE, 5, generator=g, dtype=s.DT))
    x, y = s.batch(g, q, 16, "weak")
    assert (s.diff(s.mapping(x, q, "cayley")) * y < 0).all()
    assert (s.diff(s.mapping(x, q, "gain", gain=torch.tensor(2.0))) * y > 0).all()
    a = s.batch(g, q, 16, "opposite")
    assert (s.diff(s.mapping(a[0], q, "cayley")) * a[1] > 0).all()
