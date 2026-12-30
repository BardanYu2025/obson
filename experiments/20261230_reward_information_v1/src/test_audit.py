from itertools import permutations
import pytest
import numpy as np
import panel
import audit as s


def fixture():
    rng = np.random.default_rng(319)
    c = rng.integers(-2, 3, (10, 512)).cumsum(1) + 500
    o = np.roll(c, 1, axis=1)
    o[:, 0] = 500
    t = np.stack(
        [
            np.tile(np.arange(512), (10, 1)),
            o,
            np.maximum(o, c) + 1,
            np.minimum(o, c) - 1,
            c,
        ],
        axis=2,
    )
    return t, rng.integers(1, 20, (10, 512, 3)).astype("f8")


def test_exact_frontier():
    r = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    y = np.array([[0.0, 1.0, -1.0], [1.0, -1.0, 0.0], [0.1, 0.2, 0.3]])
    lo, hi = s.bounds(r, y)
    np.testing.assert_allclose(lo, [-1 / 30, -1, 0.1])
    np.testing.assert_allclose(hi, [1 / 30, 1, 0.3])
    np.testing.assert_allclose(s.value(s.top(r), y), [0, 0, 0.2], atol=1e-12)


def test_random_envelope():
    rng = np.random.default_rng(496)
    r = rng.normal(size=(15, 8))
    u = rng.normal(size=r.shape)
    lo, hi = s.bounds(r, u, 0.95)
    for _ in range(90):
        w = rng.dirichlet(np.full(8, 0.63), len(r))
        goal = 0.95 * r.max(1) + 0.05 * r.mean(1)
        t = np.minimum(1.0, (r.max(1) - goal) / (r.max(1) - s.value(w, r)))
        w = t[:, None] * w + (1 - t[:, None]) * s.top(r)
        assert (s.value(w, r) >= goal - 1e-12).all()
        q = s.value(w, u)
        assert (lo <= q + 1e-12).all() and (hi >= q - 1e-12).all()


def test_covariance():
    r = np.array([[0.1, -0.4, 0.6, 0.3]])
    y = np.array([[0.7, 0.1, 0.4, -0.2]])

    def f(t):
        p = np.exp(t * r)
        return s.value(p / p.sum(1, keepdims=True), y)

    h = 0.00001
    np.testing.assert_allclose(
        (f(h) - f(-h)) / (2 * h), (s.center(y) * s.center(r)).mean(1)
    )


def test_permutation_mean():
    a = np.array([1, -1, 1, 0])
    b = np.array([1, 1, 0, 0])
    aligned = 0.5 + 0.5 * (a * b).mean()
    null = np.mean([0.5 + 0.5 * (a * p).mean() for p in permutations(b)])
    np.testing.assert_allclose(aligned - null, (a - a.mean()) @ (b - b.mean()) / 8)
    c = np.array([-1, 1, 0, 1])
    np.testing.assert_allclose(
        0.5 * (a * c).mean() - 0.5 * a.mean() * c.mean(),
        (a - a.mean()) @ (c - c.mean()) / 8,
    )


def test_no_cross_channel_and_sign():
    t, a = fixture()
    f = s.calc(t, a)
    mirrored = t.copy()
    mirrored[:, :, 1:] = 1000 - t[:, :, [1, 3, 2, 4]]
    g = s.calc(mirrored, a)
    for k in s.WIDTH:
        np.testing.assert_allclose(f[k], -g[k])
    for k in s.PAY:
        np.testing.assert_array_equal(f[k], g[k])
    h = s.calc(t, a[:, ::-1])
    for k in (*s.WIDTH, *s.CHEAP):
        np.testing.assert_array_equal(f[k], h[k])


def test_same_contract_only():
    t, a = fixture()
    source = np.column_stack((t[0], a[0]))
    ref = t[0].copy()
    ref[:, 1:] *= 10000
    np.testing.assert_allclose(panel.align(source, ref), a[0])
    for col in [0, 3]:
        z = ref.copy()
        z[3, col] += 1
        with pytest.raises(ValueError):
            panel.align(source, z)


def test_gallery():
    t, a = fixture()
    f = s.calc(t, a)
    ids = np.tile(np.arange(8), (2, 1))
    scores = {k: s.dot(v, ids) for k, v in f.items()}
    rec = s.packet(scores)
    for k in scores:
        np.testing.assert_allclose(scores[k], f[k][8:] @ f[k][:8].T, atol=1e-12)
    assert (rec["direction"]["order"] >= rec["volume"]["order"] - 1e-12).all()
    with pytest.raises(ValueError):
        s.dot(f[32], ids + 1)


def test_flat():
    t, a = fixture()
    t[:, :, 1:] = 1000
    a[:] = 10
    f = s.calc(t, a)
    for k in (*s.WIDTH, *s.PAY, "price", "activity"):
        assert not f[k].any()
    with pytest.raises(ValueError):
        s.calc(t, a * 0)


def test_cell():
    rng = np.random.default_rng(900)
    b = np.repeat(np.arange(24), 10)
    x = rng.normal(size=(len(b), 8))
    result = s.packet({k: x for k in [*s.PAY, *s.CHEAP, *s.WIDTH]})
    rec = s.cell(result, b, b % 3, b % 5, b >= 0, rng)
    assert (
        rec["effective"] == 24
        and rec["methods"]["inventory"]["above_activity"]["mean"] == 0
    )
    assert not rec["methods"]["volume"]["signal"]
