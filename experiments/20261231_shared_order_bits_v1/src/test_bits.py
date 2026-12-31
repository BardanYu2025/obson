from bits import hist, logp, measures, summary, shuffled, toy, streams
from study import match, decide
import numpy as np
from itertools import product


def test_bits():
    a = toy()
    assert [a[k]["net"] for k in a] == [3, 0, -1, 0, 0, 1]


def test_entropy_count():
    for n in [2, 6]:
        s = np.array([[1, *x] for x in product([-1, 1], repeat=n)])[:, None]
        h = hist(s)
        assert np.isclose(np.exp2(logp(h)).sum(), 1)
        assert np.isclose(np.exp2(logp(h.sum(2, keepdims=True))).sum(), 1)
        assert np.all(h.sum((2, 3)) == n)


def test_hand():
    a = hist(np.array([[[1, 1, -1, -1, 0, 1, 0, -1]]]))[0, 0]
    assert np.array_equal(a, [[1, 0], [1, 1]])
    assert np.isclose(np.exp2(logp(a)), 0.5 * 0.5 * 0.25)


def test_zero():
    x = np.zeros((50, 4, 128), dtype="i1")
    s = measures(x, np.arange(50) ^ 1)
    assert all(np.max(abs(v)) == 0 for v in s.values())


def test_swap():
    x = np.ones((2, 4, 128), dtype="i1")
    x[1, :, ::2] = -1
    a = measures(x, [1, 0])
    assert a["far_ordered"].mean() > 0
    y = x.copy()
    y[:, 3] = x[::-1, 3]
    assert np.isclose(measures(y, [1, 0])["far_ordered"].sum(), -a["far_ordered"].sum())
    rng = np.random.default_rng(844)
    u = rng.integers(-1, 2, (50, 4, 128))
    v = shuffled(u, rng)
    assert np.array_equal(np.sort(u, axis=2), np.sort(v, axis=2))


def test_match():
    q = np.tile(np.array([101, 102, 99, 100]), (6, 512, 1))
    rows = [
        ("A", "A", 512 * i, np.column_stack([np.arange(512) + i * 512, s]))
        for i, s in enumerate(q)
    ]
    u, ix, desc = match(rows)
    assert desc["used"] == 6 and len(ix) == 6
    assert streams(u, 4)[0].shape == (6, 4, 32)
    for t in rows:
        t[-1][200:, 4] = 101
    assert match(rows)[2] == desc


def test_intervals():
    d = summary({"a": np.arange(1000)}, np.tile(np.arange(20), 50))
    assert d["rates"]["a"][0] == 499.5 and d["effective"] == 20
    good = dict(
        n=501,
        effective=12,
        median_target_pairs=4,
        rates={
            k: [1, 0.1, 2]
            for k in ["added_excess_net", "added_ordered", "added_vs_omit"]
        },
    )
    assert decide(good) and not decide(dict(good, effective=11))
