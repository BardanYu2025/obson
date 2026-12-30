import numpy as np
from check import (
    paired,
    matrices,
    simultaneous,
    adjacent,
    profile,
    ranks,
    perm,
    halves,
    unique_records,
    unit,
    quiet,
)


def test_diagonal_signal_even_with_no_time_link():
    u = np.tile(np.eye(2), (3, 1, 1))
    # Relative strengths of contemporaneous similarities, ties across days.
    v = np.asarray([[[0.3, 0], [0, 0.9]], [[0.99, 0], [0, 0.01]], [[0.1, 0], [0, 0.1]]])
    r = matrices(u, v)
    assert (
        (r["natural"] == 1).all()
        and (r["swapped"] == 1).all()
        and (r["gain"] == 0).all()
    )
    assert (r["larger_margin"] == 0.5).all()


def test_interaction_and_direct_representation():
    x = np.random.default_rng(1).normal(size=(80, 2, 2, 128, 4))
    x.sort(axis=-1)
    x = x[..., [1, 3, 0, 2]]
    a, f = simultaneous(x)
    assert np.array_equal(a["move"], a["move_swapped"])
    assert np.array_equal(a["lost"] - a["recovered"], a["gain"])
    # Compute the same scores from explicit tensor products of half features.
    y = x.reshape(80, 2, 2, 8, 16, 4)
    z = (y[..., 1] + y[..., 2]) / 2
    z = z + z[..., ::-1]
    z = unit(z - z.mean(-1, keepdims=True)).reshape(80, 2, 2, 2, -1)
    for k, r in [("natural", z[:, :, :, 1]), ("swapped", z[:, :, ::-1, 1])]:
        w = (z[:, :, :, 0, :, None] * r[..., None, :]).reshape(80, 2, 2, -1)
        assert np.array_equal(paired(w.transpose(0, 2, 1, 3)), a[k])
    assert np.array_equal(f, quiet(x).all(2).any(1))


def test_no_boundary_price():
    x = np.random.default_rng(3).normal(size=(25, 2, 2, 64, 4))
    ch = halves(x)
    x[:, :, 0, -1, 3] += 17
    assert np.array_equal(ch[:, :, 1], halves(x)[:, :, 1])
    assert np.array_equal(ch[..., 0], (x[..., 0, 3] - x[..., 0, 0]))


def test_rank_and_permutation():
    r = np.random.default_rng(199)
    x = np.resize([0.0, 0.0, 1.0, -1.0], (16000, 16))
    u = ranks(x, r)
    np.testing.assert_allclose(np.sort(u, axis=-1), np.sort(perm(u, r, 1), axis=-1))
    v = perm(u, r, 4)
    for i in range(6):
        assert sorted(map(tuple, v[i].reshape(4, 4))) == sorted(
            map(tuple, u[i].reshape(4, 4))
        )
    assert np.abs(profile(perm(u, r, 1)).mean(0)).max() < 0.012
    assert np.array_equal(u, ranks(x**3, np.random.default_rng(199)))


def test_nonoverlap_swapping_reverses_decision():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(512, 2, 2, 16))
    v = paired(x)
    x[:, :, 1] = x[:, ::-1, 1].copy()
    assert (paired(x) + v == 1).all()
    dates = [(7, "b", "d", 1, 4, 5, 8), (7, "b", "g", 1, 4, 2, 6)]
    assert len(unique_records(dates)) == 3
    assert len(unique_records(dates + [(7, "b", "g", 9, 11, 2, 6)])) == 4
    for n in [32, 128, 512]:
        a = rng.normal(size=(36, 2, n, 4))
        a.sort(axis=-1)
        v, f = adjacent(a[..., [1, 3, 0, 2]], rng)
        assert all(
            (value.shape == (36,) and np.all((0 <= value) & (value <= 1)))
            for value in v.values()
        )
