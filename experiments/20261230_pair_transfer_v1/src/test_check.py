from types import SimpleNamespace
import numpy as np
import panel as t
import check as c


def setup_data():
    rng = np.random.default_rng(20)
    a = rng.integers(990, 1010, (60, 512, 4))
    a[:, :, 1] = a.max(2) + 1
    a[:, :, 2] = a.min(2) - 1
    tm = np.arange(len(a)) * 2000
    return SimpleNamespace(
        a=a,
        start=tm,
        end=tm + 511,
        m=20,
        n=35,
        p=np.arange(len(a)) % 6,
        identity="test",
        dropped=0,
    )


def test_no_middle_leakage():
    w = setup_data()
    widths = t.layout()
    a = t.decisions(w, widths)
    old = t.hidden(w.a[:, 172:340], widths, a["q"], a["ids"])
    w.a[:, 168:344] = 1000
    b = t.decisions(w, widths)
    for k in a:
        if k == "other":
            for name in a[k]:
                np.testing.assert_array_equal(a[k][name], b[k][name])
        else:
            np.testing.assert_array_equal(a[k], b[k])
    d = t.hidden(w.a[:, 172:340], widths, a["q"], a["ids"])
    for k in d:
        assert not d[k].any() and old[k].any()
    assert (w.p[a["q"], None] != w.p[a["ids"]]).all()


def test_rebase_same_features():
    a = setup_data().a
    widths = t.layout()
    for side, s in zip([a[:, :168], a[:, -168:]], widths[:2], strict=True):
        g, x, _ = t.view(side, s)
        h, y, _ = t.view(9 * side, s)
        np.testing.assert_array_equal(x, y)
        for b, d in zip(g, h):
            np.testing.assert_array_equal(t.flatten(b), t.flatten(d))


def test_algebraic_shortcut():
    d = np.array(
        [[[1, 0, 0, 2], [0, 0, -1, -1], [3, 4, 2, -1], [0, -1, -3, 0], [0, 0, 0, 0]]]
    )
    np.testing.assert_array_equal(t.verdict(d), [[1, 0, 0, -1, 0]])
    np.testing.assert_array_equal(t.verdict(-d), -t.verdict(d))
    q = np.array([1, 3])
    ids = np.array([[5, 19], [3, 2]])
    g = t.view(setup_data().a[:, :168], t.layout()[0])[0]
    x, e = t.compare(g, q, ids)
    z, f = t.compare(g, q, ids, True)
    np.testing.assert_array_equal(e, f)
    assert not np.array_equal(x, z)
    for j, v in enumerate(g):
        for k, a in enumerate(v):
            truth = (
                np.mean(a[q[0]] ** 2)
                + np.mean(a[ids[0, 0]] ** 2)
                - 2 * np.mean(a[q[0]] * a[ids[0, 0]])
            )
            np.testing.assert_allclose(truth, x[0, 0, j, k], atol=1e-11)


def test_duplicate_and_overlapping_time():
    ids = np.arange(5)[None]
    assert not t.legal(np.arange(5), np.arange(5) + 4, ids).any()
    assert t.legal(5 * np.arange(5), 5 * np.arange(5) + 4, ids).all()
    _, b = t.shortlist(np.ones((7, 1)), np.arange(7), 5)
    np.testing.assert_array_equal(b, np.ones((2, 5)))
    assert t.sign(np.array([1e-13, 0, -1e-13])).sum() == 0


def test_held_out_score():
    w = setup_data()
    x = w.a[:, 172:340]
    widths = t.layout()[2]
    k = sum(widths[: widths.index(128)])
    o, u = t.interior(x, widths)
    for i, j in ((0, 0), (1, 2), (3, 4)):
        y = x[:, k : k + 128]
        corr = []
        for m in (8, 32):
            s = np.sign(y[:, m - 1 :: m, 3] - y[:, ::m, 0])
            corr.append(((s[i] * s[j]).mean() - s[i].mean() * s[j].mean()) / 2)
        np.testing.assert_allclose(o[i] @ o[j], np.mean(corr), atol=1e-12)
        z = y[:, :, 3].reshape(-1, 16, 8)
        mid = z[:, :, 2:6]
        turns = ((mid > z[:, :, 1:5]) & (mid > z[:, :, 3:7])).astype(int) - (
            (mid < z[:, :, 1:5]) & (mid < z[:, :, 3:7])
        ).astype(int)
        gain = (
            (turns[i] * turns[j]).mean() - np.mean(turns[i].mean(0) * turns[j].mean(0))
        ) / 2
        np.testing.assert_allclose(u[i] @ u[j], gain, atol=1e-12)


def test_support_and_orientation():
    w = setup_data()
    a = c.summary(w)
    assert not a["passed"]
    z = c.average(
        np.array([[1, 3], [9, 9], [7, 9]]),
        np.array([[True, True], [False, False], [True, False]]),
    )
    np.testing.assert_array_equal(z, [2, 7])
    r = c.bounds({"x": np.ones(20)}, np.arange(20))
    np.testing.assert_array_equal(r["ci"]["x"], [1.0, 1.0])
    assert r["effective"] == 20
    assert a["panels"]["main/all/all_pairs"]["sum_agrees"] == 1.0
