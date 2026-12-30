import itertools
import numpy as np
import torch
import condition as c
import synthetic as s


def test_expectation_full_enumeration():
    x = np.array([[1, 1, 0, 1], [0, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]], bool)
    options = []
    for row in x:
        pos = np.flatnonzero(row).tolist()
        options.append(
            list(itertools.combinations(pos, 2))
            if len(pos) > 1
            else [(pos[0], pos[0])]
            if pos
            else [(None, None)]
        )
    for j, a in enumerate(c.two_draws(x[None, None])):
        samples = []
        for realization in itertools.product(*options):
            w = np.zeros_like(x)
            for i, p in enumerate(realization):
                if p[j] is not None:
                    w[i, p[j]] = True
            samples.append(c.agreement(w[None, None]))
        np.testing.assert_allclose(c.expected_order(a), np.mean(samples, 0), atol=1e-12)


def test_reverse_swaps():
    x = np.random.default_rng(4).integers(2, size=(2, 4, 5, 6)).astype(bool)
    a, b = c.two_draws(x)
    u, v = c.two_draws(x[..., ::-1])
    np.testing.assert_allclose(a, v[..., ::-1])
    np.testing.assert_allclose(c.expected_order(u), -c.expected_order(b), atol=1e-12)


def test_two_wide_addresses():
    x = np.arange(4 * 5).reshape(1, 4, 1, 5)
    assert c.doubled(x).tolist() == x.reshape(1, 2, 1, 10).tolist()


def test_timeless_and_hole():
    v = np.full((6, 512, 4), 42)
    r = c.features(v, False)
    assert not r["target"].any() and not r["odd"].any()
    assert not c.ask(r["sample"], c.examples(r["sample"], r["odd"])).any()


def test_parity():
    g = np.random.default_rng(2)
    c1 = g.integers(2, 100, (60, 512, 1))
    x = c1 + np.array([0, 1, -1, 0])
    y = x.copy()
    y[:, 1::2, :] = [300, 300, 300, 300]
    a, b = c.features(x, False), c.features(y, False)
    for k in a:
        if k != "target":
            np.testing.assert_array_equal(a[k], b[k])
    assert not np.array_equal(a["target"], b["target"])


def test_same_matrix_algebra():
    r = np.random.default_rng(88)
    x, y, b = (
        r.normal(size=(30, 11)),
        r.choice([-1, 1], (5, 3, 2)),
        r.normal(size=(18, 11)),
    )
    bank = c.examples(x, y)

    def pairs(v):
        return torch.from_numpy(np.stack(c.relations(v), axis=1))

    u, t = pairs(x), pairs(b)
    q = s.query(u, torch.Tensor(y.reshape(-1, 2)).double(), t)
    np.testing.assert_array_equal(c.ask(b, bank), q.sign().numpy().reshape(-1, 3, 2))
    np.testing.assert_allclose(
        s.query(u, torch.Tensor(y.reshape(-1, 2)).double().flip(1), t).numpy(),
        q.flip(1).numpy(),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        q.numpy().mean(1),
        ((t[:, 0].numpy() @ bank[0]) * t[:, 1].numpy()).sum(1),
        atol=1e-11,
    )


def test_invariant():
    r = np.random.default_rng(98)
    x, y, b = (
        r.normal(size=(60, 15)),
        r.choice([-1, 1], (10, 3, 2)),
        r.normal(size=(48, 15)),
    )
    rot = np.linalg.qr(r.normal(size=(15, 15)))[0]
    v = c.ask(b, c.examples(x, y))
    np.testing.assert_array_equal(v, c.ask(b @ rot, c.examples(x @ rot, y)))
    np.testing.assert_array_equal(v, c.ask(b, c.examples(x, y[..., ::-1]))[..., ::-1])


def test_inverse_and_gradient():
    g = torch.Generator().manual_seed(78)
    frame = s.qr(torch.randn(40, 5, generator=g, dtype=s.DT))
    x, y = s.episode(g, frame, 32, "train")
    p = torch.randn(40, 5, generator=g, dtype=s.DT, requires_grad=True)
    gain = torch.tensor(2.0, dtype=s.DT, requires_grad=True)
    out = s.mapping(x, s.qr(p), "joint", gain=gain)
    s.loss(s.dif(out), y, "joint").backward()
    assert p.grad.norm() > 0 and abs(gain.grad) > 0
    torch.testing.assert_close(
        x, s.mapping(out, s.qr(p), "joint", True, gain), atol=1e-6, rtol=0
    )


def test_no_test_labels():
    g = torch.Generator().manual_seed(37)
    d = torch.randn(64, 2, 30, dtype=s.DT, generator=g)
    y = torch.randn(64, 2, dtype=s.DT, generator=g).sign()
    q = s.query(d[:32], y[:32], d[32:])
    y[32:] *= -1
    torch.testing.assert_close(q, s.query(d[:32], y[:32], d[32:]))
    torch.testing.assert_close(
        -q, s.query(d[:32], y[:32], -d[32:] * torch.tensor([1, -1])[None, :, None])
    )
