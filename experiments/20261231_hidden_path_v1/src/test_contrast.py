from collections import Counter
import numpy as np
from audit import contrasts, report, blocked
from contrast import twins, features, order, complex_history, panel, outcomes


def parents():
    r = np.random.default_rng(31)
    q = np.tile([100, 106, 99, 100], (6, 18, 1))
    q[:, :, 0] += r.integers(-1, 2, (6, 18))
    q[:, -1] = [100, 106, 99, 103]
    t = np.arange(0, 18 * 5, 5)[None, :] + np.arange(6)[:, None] * 1440 + 550
    return q, t, np.arange(6), np.zeros(6, bool)


def test_matching():
    q, t, p, h = parents()

    def run():
        return twins(q, t, p, h, 5, Counter())

    assert len(run()) == 3
    q[0, -1, 3] += 1
    assert len(run()) == 2
    h[2] = True
    assert len(run()) == 1
    q[4, -2, 3] -= 1
    assert len(run()) == 0
    q, t, p, h = parents()
    t[0, -1] += 30
    assert len(run()) == 2
    assert twins(q, t, p * 0, h, 5, Counter()).shape == (0, 2)


def test_path_sealed():
    q, t, _, _ = parents()
    y = np.tile([100, 101, 100, 101], (6, 5, 1))
    y[:, 1, 1] = 106
    y[:, 3, 2] = 99
    y[:, -1, 3] = 103
    assert (order(y) == 1).all()
    assert (order(y[:, ::-1]) == -1).all()

    def read():
        return features(q, t, np.random.default_rng(66))

    orig = read()
    a = outcomes(q, y)
    y[:, 0, 2] = 99
    y[:, 2, 3] = 100
    assert (order(y) == 0).all()
    assert not np.array_equal(a["path"], outcomes(q, y)["path"])
    for k, v in read().items():
        assert np.array_equal(v, orig[k])


def test_complexity():
    q = np.tile([100, 102, 98, 101], (2, 16, 1))
    q[0, ::2, 3] = 99
    assert complex_history(q).tolist() == [True, False]


def test_panel():
    rows = []
    for i in range(2):
        time = 540 + 1440 * i + np.arange(480)
        y = np.tile([100, 101, 99, 100], (480, 1))
        hi = 0 if i == 0 else 4
        y[hi::5, 1] = 102
        y[4 - hi :: 5, 2] = 98
        rows.append(
            (
                "early",
                "X",
                "X1",
                i * 512,
                time,
                y,
                np.tile([100, 102, 98, 100], (96, 1)),
                None,
            )
        )
    a = panel(rows, 5, Counter())
    assert len(a["path"]) == 79
    assert np.all(a["sequence"] == 2)
    assert np.all(a["ordered"] == 0)


def fixture(seed, swap=False):
    r = np.random.default_rng(seed)
    n = 2200
    x = {
        k: r.standard_normal((n, 3))
        for k in ("bag", "recent", "ordered", "permuted", "coarse")
    }
    sign = np.sign(x["ordered"][:, :1])
    x.update(
        path=x["ordered"][:, :2] * 0.2 + r.normal(0, 0.03, (n, 2)),
        activity=r.normal(0, 1, (n, 3)),
        sequence=2 * sign,
        first=np.column_stack([sign, -sign]),
        product=np.array(list("abcdefghij") * 220),
        block=np.repeat(np.arange(22), 100),
    )
    if swap:
        x["path"] *= -1
    return x


def test_known_order_and_reverse():
    train = fixture(72)
    for reverse in [False, True]:
        target = fixture(34, reverse)
        stats, _ = contrasts(train, target)
        a = report(stats, target, np.ones(2200, bool))
        assert a["pass_screen"] != reverse
        assert a["opposite"] == 2200


def test_no_evidence():
    x = fixture(42)
    for k in ("ordered", "permuted", "coarse", "recent", "bag"):
        x[k] *= 0
    z, _ = contrasts(x, fixture(60))
    assert np.all(z["path"]["order"][:, 1] == 0.5)
    assert blocked(np.zeros(3), np.zeros(3), np.arange(3), np.arange(3)) is None
