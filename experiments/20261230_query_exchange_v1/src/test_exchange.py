import itertools
import numpy as np
import exchange as ex


def test_exact_permutation_null_preserves_repeats():
    x = np.array([[1, 2], [4, 2], [6, -2], [0, 2], [8, 4], [9, -3.0]])
    y = np.array([[1, 4], [1, 4], [2, -2], [2, 4], [1, 2], [1, 1.0]])
    group = np.array([0, 0, 0, 1, 1, 2])
    diff, s = ex.exchange(x, y, group)
    null = []
    for g in np.unique(group):
        i = np.flatnonzero(group == g)
        null.append(
            np.mean([ex.dot(x[i], y[list(p)]).sum() for p in itertools.permutations(i)])
        )
    np.testing.assert_allclose(s["shuffled"], 100 * sum(null) / len(x))
    np.testing.assert_allclose(s["real"] - s["shuffled"], diff.mean())
    np.testing.assert_allclose(
        s["paired"], 100 * s["query_rms"] * s["winner_rms"] * s["alignment"]
    )
    assert diff[-1] == 0


def test_same_counts_different_choices():
    x = np.array([[1], [-1.0]])
    a = ex.exchange(x, x, [1, 1])[1]
    b = ex.exchange(x, -x, [1, 1])[1]
    assert (
        a["paired"] == 100
        and b["paired"] == -100
        and a["shuffled"] == b["shuffled"] == 0
    )


def test_candidate_only_is_zero():
    x = np.eye(5)
    y = np.arange(5)[:, None] * np.ones((5, 5))
    y[:3] = y[0]
    y[3:] = y[-1]
    diff, s = ex.exchange(x, y, [1, 1, 1, 2, 2])
    assert not diff.any() and s["alignment"] is None


def test_opportunities_and_ties():
    rank, d = ex.exposure(
        np.array(["a", "b", "c", "c"]),
        np.array(["b", "a", "b", "b"]),
        np.array([0, 1, 0, 3]),
        np.array([1.0, 2.0, 3.0, 1.0]),
    )
    np.testing.assert_allclose(rank, [100 / 3, 50, 100 / 3, 100 / 3])
    assert d["unique"] == 3 and d["max_per_10000_opportunities"] == 10000
    assert d["count_histogram"] == {"0": 1, "1": 2, "2": 1}


def test_grouped_intervals():
    for n, expected in [(15, "open"), (17, "up")]:
        z = ex.band(dict(score=np.ones(2 * n)), np.repeat(np.arange(n), 2))
        assert z["contrasts"]["score"]["status"] == expected


def test_amplitude_price_units():
    rng = np.random.default_rng(1)
    x = rng.integers(90, 110, (5, 512, 4))
    x[:, :, 1] = x.max(2)
    x[:, :, 2] = x.min(2)
    np.testing.assert_allclose(ex.amplitude(x), ex.amplitude(x * 42))
