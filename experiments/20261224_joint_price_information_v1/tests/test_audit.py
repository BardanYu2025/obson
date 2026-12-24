"""Pure synthetic tests. No market files."""

import numpy as np
from src import audit as a


def test_dense_inverse_and_interaction():
    row = np.eye(8, dtype=int)
    w = a.walsh(row)
    assert np.all(abs(w) == 1) and np.array_equal(w @ w, 8 * row)
    assert a.counterexample()["minimum_affine_mse"] == 1


def test_tail_assignment_is_never_visible():
    rng = np.random.default_rng(9182)
    x = np.tile([100, 102, 98, 100], (7, 512, 1))
    x[:, :, 1:3] += rng.integers(-1, 2, size=(7, 512, 1))

    def masked(y):
        time = np.tile(np.arange(192), (7, 1))
        return a.inputs(y[:, :256], a.public(y[:, 320:]), time, 1)

    ref = masked(x)
    t = a.direction(x)
    x[:, 320:, 1:3] = 200 - x[:, 320:, [2, 1]]
    assert np.array_equal(a.direction(x)[:, 320:], -t[:, 320:])
    for first, second in zip(ref, masked(x)):
        assert np.array_equal(first, second)
    x[:, :256, 1:3] = np.tile([103, 99], (7, 256, 1))
    x[:, :128, 1:3] -= 2
    assert np.all(masked(x)[2] == 1)
    x[:, :256, 1:3] = np.tile([[103, 99], [101, 97]], (7, 128, 1))
    assert np.all(masked(x)[2] == 0)


def test_pairs_and_tail_never_cross_session_gap():
    x = np.tile([100, 103, 99, 100], (1, 512, 1))
    time = np.arange(192)[None, :]
    time[:, 10:] += 60
    x[:, 325] = [100, 102, 98, 100]
    _, ok, _ = a.inputs(x[:, :256], a.public(x[:, 320:]), time, 1)
    assert np.flatnonzero(~ok[0]).tolist() == [4, 5, 9]
    assert np.flatnonzero(~(ok[0, :-1] & ok[0, 1:])).tolist() == [3, 4, 5, 8, 9]


def test_prices_unrelated_to_hidden_summary():
    rng = np.random.default_rng(123)
    x = rng.integers(0, 2**36, size=(3, 512, 4))
    x[0, 0] = [0, 2**24 - 1, 2**24, 2**36 - 1]
    m = rng.uniform(-1, 1, (3, a.K, 3))
    raw = a.record(x, m)
    assert len(raw) == 3 * 4096 * 4
    q, r = a.reopen(raw)
    assert np.array_equal(q, x) and np.array_equal(r, m.astype("<f4"))
    assert np.array_equal(a.reopen(a.record(x * 0, m))[1], r)


def test_conditional_marginals_and_support():
    y = np.array([[-1, -1], [1, 1], [-1, -1], [1, -1]], dtype=int)
    k = np.zeros((4, 1), int)
    table = a.tables(k, np.zeros(4, int), np.array([1, 1, 0, 0]), k == 0, y, 2)
    for ix in [0, 1, 2, 162]:
        p = a.probabilities(table[:, ix])
        assert np.allclose(p @ a.LABELS, [[0, -0.5]] * 3)
        assert np.allclose(p[0], [0.375, 0.125, 0.375, 0.125])
        assert np.allclose(p[1], [0.5, 0, 0.25, 0.25])
    assert np.array_equal(table[2, :2, 2], [0, 0.5])


def test_dates_complete_and_disjoint():
    rng = np.random.default_rng(123)
    cells = []
    runs = []
    for u, day in enumerate(
        [
            "2018-01-01",
            "2018-12-31T23:00",
            "2019-01-01",
            "2021-01-01",
            "2022-01-01",
            "2023-01-01",
        ]
    ):
        x = np.tile([0, 100, 102, 98, 100], (512, 1))
        x[:, 0] = a.minute(day) + np.arange(512)
        x[:, 2:4] += rng.choice([-1, 1], size=(512, 1))
        cells.append(x)
        runs.append(("P", "C", 1, "train" if u < 5 else "test", 512 * u, 512))
    report = a.analyze(np.vstack(cells), runs, 1, 5)
    assert report["restored"] == 9 and report["skipped"] == 1
    assert report["pair"]["cases"] == 382 and report["triple"]["cases"] == 380
    assert not report["pair"]["covered"]
    assert report["pair"]["means"]["independent"] >= 0
