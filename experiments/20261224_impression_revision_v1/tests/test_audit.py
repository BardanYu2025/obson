import numpy as np
from src.audit import windows, fetch, minute, statistics, KEYS
from src.revise import (
    N,
    K,
    L,
    ASK,
    SCORE,
    preview,
    attributes,
    errors,
    reference,
    select,
    evaluate,
    retrieve,
    T,
    improvement,
)


def fake(n):
    g = np.random.default_rng(5198)
    c = 3000 + np.cumsum(g.integers(-6, 7, (n, N)), 1)
    o = np.column_stack([np.full(n, 3000), c[:, :-1]])
    return np.stack([o, np.maximum(o, c) + 5, np.minimum(o, c) - 5, c], 2)


def test_no_extra_glimpses():
    x = fake(200)
    c = x[:, :, 3].reshape(-1, K, L)
    h = preview(x)
    ref = reference(h[1:], c[1:])
    first = h[:1]
    v = c[:1].copy()
    where = select(first, ref)
    a = evaluate(first, v, ref)
    for k, ix in where.items():
        j, u = divmod(int(ix[0]), 3)
        unseen = v.copy()
        unseen[:, :, ASK] += 3
        unseen[0, j, ASK[u]] -= 3
        assert (
            evaluate(first, unseen, ref)[0][0, KEYS.index(k)] == a[0][0, KEYS.index(k)]
        )
    shifted = x[:1].copy()
    shifted[:, ASK, 3] += 1
    assert np.array_equal(preview(shifted), first)
    assert len(SCORE) == 124 and not np.intersect1d(SCORE, ASK).size


def test_slopes_direct():
    x = fake(400)
    h = preview(x)
    c = x[:, :, 3].reshape(-1, K, L)
    ref = reference(h, c)
    p, f = attributes(h)
    d = errors(h, c, np.arange(L))
    for s in np.unique(f["local"]):
        ix = f["local"] == s
        w = p[ix]
        e = d[ix] - np.average(d[ix], axis=0, weights=w)
        for a, r in enumerate(ASK):
            slope = np.linalg.lstsq(
                e[:, r, None] * np.sqrt(w[:, None]),
                e[:, SCORE] * np.sqrt(w[:, None]),
                rcond=None,
            )[0][0]
            np.testing.assert_allclose(slope, ref["beta"][s, a], atol=1.0e-10)
            corrected = e[:, SCORE] - e[:, r, None] * slope
            gain = (e[:, SCORE] ** 2 - corrected**2).mean(1)
            np.testing.assert_allclose(
                np.average(gain, weights=w), ref["book"]["local"][s, a], atol=1.0e-10
            )


def test_only_close_consumed():
    x = fake(2)
    c = preview(x)
    ref = reference(c, x[:, :, 3].reshape(-1, K, L))
    at = np.array([1, 1])
    j, u = retrieve(c, ref, at, x[:, 63, 3], "tent")
    np.testing.assert_array_equal(j, [0, 0])
    assert u.shape == (2, len(SCORE))
    assert (np.minimum(2 * T[SCORE], 2 * (1 - T[SCORE])) > 0).all()


def test_same_scale_and_shift():
    x = fake(160)
    y = 3 * x + 25

    def test(t):
        h = preview(t)
        c = t[:, :, 3].reshape(-1, K, L)
        return evaluate(h[-20:], c[-20:], reference(h[:-20], c[:-20]))

    (a, ix), (b, iy) = test(x), test(y)
    np.testing.assert_allclose(a, b, atol=1.0e-13)
    for name in ix:
        np.testing.assert_array_equal(ix[name], iy[name])


def test_flat_does_not_carry_signal():
    x = fake(50)
    ref = reference(preview(x), x[:, :, 3].reshape(-1, K, L))
    x[:] = 78
    val, _ = evaluate(preview(x), x[:, :, 3].reshape(-1, K, L), ref)
    assert np.all(val == 0)
    a = np.zeros((1, L))
    assert not improvement(a, ref["common"]).any()


def test_order_controls():
    h = preview(fake(1))
    h[0, :, 3] = h[0, :, 2]
    h[0, 1, 3] = h[0, 1, 1]
    q = h[:, [0, 2, 1, 3]]
    assert attributes(h)[1]["bag"][0, 0] == attributes(q)[1]["bag"][0, 0]
    assert attributes(h)[1]["context"][0, 0] != attributes(q)[1]["context"][0, 0]
    m = h[:, :, [3, 1, 2, 0]]
    assert np.array_equal(attributes(m)[1]["symmetric"], attributes(h)[1]["symmetric"])


def test_partitions():
    start = minute("2021-01-01") - N - 1
    tape = np.column_stack([np.arange(4 * N) + start, fake(4).reshape(-1, 4)])
    runs = [["a", "a01", 1, "train", 0, 3 * N], ["a", "a02", 1, "dev", 3 * N, N]]
    ids, _, _, _, a, b = windows(runs, tape, 1, 3)
    assert a.tolist() == [True, False, False] and b.tolist() == [False, False, True]
    left, _ = fetch(tape, ids[:1])
    np.testing.assert_equal(left, preview(tape[:N, 1:].reshape(1, N, 4)))


def test_equal_losses_do_not_pass():
    y = np.ones((40, len(KEYS)))
    result = statistics(
        y,
        minute("2021-01-01") + np.arange(len(y)) * 1440 * 15,
        np.array(["a"] * 40),
        np.arange(40) % 4,
    )
    assert result["decision"]["supported"]
    assert not result["decision"]["combined"]
