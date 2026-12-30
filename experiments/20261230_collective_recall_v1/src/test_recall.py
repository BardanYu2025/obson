import numpy as np
from recall import descent, notes, witness, observations, rowdot, votes, win
from paired import decide, both
from audit import bands


def test_gradient_and_actual_derivative():
    rng = np.random.default_rng(8)
    q = rng.normal(size=(4, 9))
    x = rng.normal(size=(4, 5, 9))
    t = rng.normal(size=(4, 5))
    p = votes(t)
    g, _ = descent(q, x, p)
    np.testing.assert_allclose(g.sum(1), 0, atol=1e-14)
    eps = 1e-6
    for j in range(5):
        h = eps * np.eye(5)[j]
        delta = (descent(q, x, votes(t - h))[1] - descent(q, x, votes(t + h))[1]) / (
            2 * eps
        )
        np.testing.assert_allclose(g[:, j], delta, atol=3e-9)
    util = rng.normal(size=p.shape)
    direct = rowdot(p * (util - rowdot(util, p)[:, None]), g)
    finite = rowdot((votes(t + eps * g) - votes(t - eps * g)) / (2 * eps), util)
    np.testing.assert_allclose(finite, direct, atol=1e-9)


def test_split():
    rng = np.random.default_rng(90)
    x = np.sort(rng.integers(90, 150, size=(3, 512, 4)), 2)[:, :, [1, 3, 0, 2]]
    y, c = observations(x)
    a = x.copy()
    a[:, 1::2] = 140
    a[:, ::2, 0] = a[:, ::2, 1]
    a[:, ::2, 3] = a[:, ::2, 2]
    y0, c0 = observations(a)
    for u, v in zip((y, *c), (y0, *c0), strict=True):
        np.testing.assert_array_equal(u, v)
    a = x.copy()
    a[:, ::2] = 120
    b = witness(x[:, 1::2, ::3])
    for k, v in witness(a[:, 1::2, ::3]).items():
        np.testing.assert_array_equal(b[k], v)
    np.testing.assert_allclose(notes(2 * x[:, ::2, 1:3]), y)
    assert y.shape == (3, 1545)
    np.testing.assert_allclose(rowdot(y, y), 1)
    np.testing.assert_equal(notes(np.ones((3, 256, 2))), 0)


def test_two_equivalence_and_tie():
    rng = np.random.default_rng(99)
    x = rng.normal(size=(16, 5))
    q, h = np.arange(8).reshape(-1, 2), np.arange(8, 16).reshape(-1, 2)
    gap = (
        both(x, q, h)
        - (rowdot(x[h[:, 0]], x[h[:, 0]]) - rowdot(x[h[:, 1]], x[h[:, 1]]))[:, None] / 2
    )
    for j in range(2):
        v = x[q[:, j]]
        g = descent(v, x[h], np.full((4, 2), 0.5))[0]
        np.testing.assert_allclose(4 * g[:, 0], gap[:, j])
        err = ((v[:, None] - x[h]) ** 2).sum(2)
        np.testing.assert_array_equal(decide(g[:, 0]), np.sign(err[:, 1] - err[:, 0]))
    np.testing.assert_allclose(win(np.zeros((1, 5))), 0.2)


def test_mean_trap():
    x = np.array([[[-1.0, 0.0], [1.0, 0.0]]])
    g, loss = descent(np.zeros((1, 2)), x, np.array([[0.5, 0.5]]))
    np.testing.assert_equal(g, 0)
    np.testing.assert_equal(loss, 0)
    assert np.all(np.linalg.norm(x, axis=2) == 1)


def test_order_and_background():
    o = np.arange(1, 257)
    z = np.stack([o, o], 1)[None]
    for x in witness(z).values():
        np.testing.assert_allclose(x, 0)
    changed = z.copy()
    changed[:, :32] += 200
    assert np.linalg.norm(witness(changed)["background"]) > 0
    assert np.linalg.norm(witness(changed)["order"]) > 0


def test_block_floor():
    for n in (15, 16):
        d = bands(np.arange(n), dict(one=np.ones(n)))
        assert d["effects"]["one"]["up"] == (n >= 16)
