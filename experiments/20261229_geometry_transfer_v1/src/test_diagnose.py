import numpy as np

from diagnose import bank, facts, match, ordinal, rank, stats, unit


def test_ordinals_and_ties():
    for width in (8, 32, 128):
        x = np.random.default_rng(width).integers(-2, 3, (5, 512))
        a, b = ordinal(x, width)
        for i in range(len(x)):
            row = x[i].reshape(-1, width)
            for j, v in enumerate(row):
                p, q = np.triu_indices(width, 1)
                assert a[i, j] == np.sign(v[q] - v[p]).mean()
                if j:
                    assert b[i, j - 1] == np.sign(v[:, None] - row[j - 1]).mean()
        a, b = ordinal(np.arange(512)[None], width)
        assert (a == 1).all() and (b == 1).all()
        a, b = ordinal(np.zeros((2, 512)), width)
        assert not a.any() and not b.any()


def test_price_scale_mirror_and_zero():
    q = np.random.default_rng(5).integers(1000, 1100, (3, 512, 4)).astype("f8")
    q[:, :, 1] = q.max(2)
    q[:, :, 2] = q.min(2)
    q[0] = 42
    for (name, a), (_, b), (_, c) in zip(
        facts(q), facts(q * 5 + 77), facts(-q[:, :, [0, 2, 1, 3]]), strict=True
    ):
        np.testing.assert_allclose(a, b)
        if name.startswith("activity"):
            np.testing.assert_allclose(a, c)
            np.testing.assert_allclose((a**2).sum(1), 1)
        else:
            assert not a[0].any()
            np.testing.assert_allclose(a, -c)


def test_monotone_inheritance_and_linear_false_positive():
    # A and B lie on either side of q. Reweighting the second axis alone
    # corrects a ranking with no nonlinear interaction or learned mapping.
    q = np.array([[1.0, 1.0]])
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 1.0]])
    z = np.vstack([a, b, np.zeros((6, 2)), q])
    z[0, 1] = 0.1
    ids = np.arange(8)[None]
    score = match(z, ids, cosine=True)
    assert rank(score)[0, 0] == 1
    rot = np.array([[0.6, 0.8], [-0.8, 0.6]])
    np.testing.assert_allclose(match(z @ rot, ids, cosine=True), score)
    np.testing.assert_array_equal(rank(score), rank(np.exp(score)))
    assert rank(match(z * [1.0, 3.0], ids, cosine=True))[0, 0] == -1
    assert rank(match(z, ids, cosine=False))[0, 0] == 1


def test_four_corners():
    # A binary fact cancels across two true switches. Independent features
    # can also have nonzero mixed difference AFTER cosine normalisation.
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])

    def mixed(u):
        return u[1] - u[0] - u[3] + u[2]

    assert np.allclose(mixed(x), 0) and np.linalg.norm(mixed(unit(x))) > 0.1
    a = np.array([0.0, 1.0, 0.0, 0.0])
    b = np.array([1.0, 1.0, 0.0, 1.0])
    assert mixed(a) == -mixed(b) == 1
    # Sensitive to a generic nonlinearity, not necessarily to the fact.
    assert mixed(x[:, 0] * x[:, 1]) == -1


def test_gallery_no_crossing_and_stats():
    end = np.repeat(np.arange(5) * 28 * 1440, 20)
    a = {"calendar": (np.tile(np.repeat(["A", "B"], 10), 5), end - 511, end)}
    b = {"calendar": (np.tile(["B", "A"], 50), end + 500000, end + 500511)}
    ids, g = bank(a, b)
    np.testing.assert_array_equal(ids, bank(a, b)[0])
    assert ids.shape == (100, 8)
    assert all(len(set(g[(ids == j).any(1)])) == 1 for j in np.unique(ids))
    s = stats(g, b["calendar"][0])(np.ones(100) * 0.5)
    assert all(np.isclose(v, 0.5) for v in s.values())
