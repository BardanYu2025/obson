import numpy as np
from src import query, fine
from src.ask import order, mark, match, positions, snippets, ask
from src.codec import D, N, NAMES, scale, write, read, coordinates
from src.study import windows, minute


def source():
    g = np.random.default_rng(4)
    y = g.integers(1, 1000, size=(5, N, 4))
    y[:, :, 1] = y.max(2)
    y[:, :, 2] = np.minimum(y[:, :, 2], np.minimum(y[:, :, 0], y[:, :, 3]))
    y += 3 * 2**24
    return y, np.eye(256, D)


def layout():
    g = np.random.default_rng(20)
    v = np.eye(256, D)
    v[:56] = np.linalg.qr(g.normal(size=(D, 56)))[0].T
    data = g.normal(size=(150, 56))
    data[:, 24:] *= np.linspace(2, 0.5, 32)
    q = query.fit(v, data, np.arange(150) % 3)
    return v, q


def test_first_only():
    b, _ = source()
    v, q = layout()
    x, w = scale(b)
    h, true, u = query.write(x, v, q, "shared")
    z = fine.pack(x, w, h, true, u, v)
    assert h.nbytes == 128 * len(x)
    broken = z.copy()
    broken[:, 32:] = np.nan
    y, got = query.preview(broken[:, :32], v, q, "shared")
    np.testing.assert_allclose(u, got, rtol=0, atol=1e-12)
    assert np.isfinite(y).all()
    h[:, 24:] += 2.0
    y2, got2 = query.preview(h, v, q, "shared")
    assert not np.array_equal(y, y2)
    np.testing.assert_array_equal(got, got2)


def test_absolute_and_sign():
    qtable, q = layout()
    a = np.random.default_rng(0).normal(size=(6, 24)).astype("f4")
    for k in ("shared", "motion", "kernel", "diagonal", "fixed"):
        v = query.frame(a, q, k)
        np.testing.assert_allclose(v, query.frame(-4 * a, q, k), atol=1e-10)
        np.testing.assert_allclose(v[0].T @ v[0], np.eye(8), atol=1e-12)
        np.testing.assert_allclose(v[0], query.frame(a[:1], q, k)[0], atol=1e-10)
        np.testing.assert_allclose(
            (v[0].T @ qtable[24:56]) @ qtable[:24].T, 0, atol=1e-13
        )


def test_full_price_and_no_direct_cancellation():
    b, _ = source()
    v, q = layout()
    x, w = scale(b * 200000)
    for mode in ("fixed", "shared"):
        h, t, u = query.write(x, v, q, mode)
        z = fine.pack(x, w, h, t, u, v)
        raw, leak = fine.restore(z, v, q, mode)
        low, _ = fine.restore(z, v, q, mode, False)
        assert leak < 1e-9 and (np.rint(raw) == b * 200000).all()
        assert np.abs(low - raw).max() > 0.5
        changed = z.copy()
        changed[:, 68 : 68 + D] += query.decode(t, u, v)
        y, _ = fine.restore(changed, v, q, mode, False)
        assert (abs(y - low) / 200000000).max() < 2e-6
        changed[:, :24] = 0
        y2, _ = fine.restore(changed, v, q, mode, False)
        assert (abs(y2 - low) / 200000000).max() > 0.01


def test_correction_precision():
    g = np.random.default_rng(453)
    x = g.uniform(-45, 45, size=(20, 2048))
    x[0, :] = -0.0
    hi, lo = fine.split(x)
    assert lo.shape == (len(x), 1366) and lo.max() < 2**24
    assert (
        np.abs(fine.join(hi, lo) - x) <= np.spacing(abs(hi)).astype(float) / 130000
    ).all()


def test_learned_association_has_a_signal_only_with_information():
    # Same overall y moments, unequal or equal orientation given a. Frozen fixtures only.
    v = np.eye(256, D)
    z = np.eye(24).repeat(8, axis=0)
    group = np.repeat(np.arange(3), len(z))
    a = np.tile(z, (3, 1))
    y = np.eye(32)[np.tile(np.arange(8), len(a) // 8)]
    y[:, 8:] = 0.01
    for informative in (True, False):
        x = y.copy()
        if informative:
            x[np.where(a.argmax(1) % 2 != 0)[0]] = np.roll(
                x[np.where(a.argmax(1) % 2 != 0)[0]], 8, axis=1
            )
        q = query.fit(v, np.hstack((a, x)), group)
        b = query.frame(a[:10].astype("f4"), q, "kernel")
        overlap = np.sum((b[0].T @ b[-1]) ** 2)
        assert overlap < 0.01 if informative else abs(overlap - 8) < 1e-6


def test_address_limit_and_ties():
    x = np.zeros((1, D))
    x[:, 255] = -2.0
    v = np.eye(256, D)
    h = write(x, v, "adaptive")
    _, i = coordinates(h, "adaptive")
    assert i.tolist() == [[255] + list(range(23))]
    assert np.array_equal(x, read(h, v, "adaptive"))


def test_minimum_residual():
    b, v = source()
    x, _ = scale(b)
    h = write(x, v, "adaptive")
    y = read(h, v, "adaptive")
    np.testing.assert_allclose(
        (x * x).sum(1) - (h[:, :24].astype(float) ** 2).sum(1),
        ((x - y) ** 2).sum(1),
        rtol=1e-7,
    )
    assert np.all(
        ((x - y) ** 2).sum(1)
        <= ((x - read(write(x, v, "same_count"), v, "same_count")) ** 2).sum(1)
    )


def test_window_end_and_no_overlap():
    tape = np.zeros((2048, 5), int)
    tape[:, 0] = minute("2021-01-01") + np.arange(-1024, 1024)
    s = windows(
        [
            ["A", "u", 1, "train", 0, 1278],
            ["A", "u", 1, "test", 1278, 510],
            ["A", "x", 1, "train", 1536, 512],
        ],
        tape,
        1,
        3,
    )
    assert s[0].tolist() == [0, 512, 1536]
    assert s[-2].tolist() == [True, True, False] and s[-1].tolist() == [
        False,
        False,
        True,
    ]


def test_peaks():
    y = np.full((4, 64, 4), 20)
    y[:, 3, 1] = 21
    y[:, 46, 2] = 19
    y[1, 50, 1] = 21
    y[2] = y[2, ::-1]
    y[3, 46, 1] = 21
    assert order(y)[0].tolist() == [-1, 0, 1, 0]
    z = y.copy()
    z[0, 12, 1] = 23
    assert mark(y, z)[0].tolist() == [True, False, True, False]
    assert mark(y, z)[1].tolist() == [False, False, True, False]


def test_no_reuse():
    k = np.array([7, 7, 8, 7, 8, 9])[:, None]
    d = np.array([1, 1, 1, -1, -1, -1])
    assert match(k, d, np.arange(6)).tolist() == [[3, 0], [4, 2]]
    assert match(k, np.ones_like(d), np.arange(6)).shape == (0, 2)


def test_fixed_phase_before_scoring():
    b, _ = source()
    for n in (64, 128, 512):
        p = positions(len(b), n)
        assert (np.diff(p, axis=1) >= n).all() and (p + n <= N).all()
        y = snippets(b, p, n)
        assert np.array_equal(y[-1], b[-1, p[-1, -1] : p[-1, -1] + n])
        out = {k: b.reshape(len(b), D) for k in NAMES}
        a, pairs, _, st = ask(b, out, np.arange(len(b)), np.arange(len(b)), n)
        assert np.array_equal(st, p) and a["natural_joint"]["means"]["fixed"] == 1
        out2 = {k: out[k] * 0 for k in NAMES}
        r, pairs2, _, _ = ask(b, out2, np.arange(len(b)), np.arange(len(b)), n)
        assert (
            np.array_equal(pairs, pairs2) and r["natural_joint"]["means"]["fixed"] == 0
        )


def test_extra_indices_are_explicit_and_billed():
    x = np.random.default_rng(78).normal(size=(3, D))
    v = np.eye(256, D)
    head = write(x, v, "extra_eight")
    assert head.shape == (len(x), 40)
    y = read(head, v, "extra_eight")
    np.testing.assert_allclose(x[:, :24], y[:, :24], rtol=1e-6)
    assert (y[:, 24:56] != 0).sum() == 8 * len(y) and not y[:, 56:].any()
    assert np.all(((x - y) ** 2).sum(1) <= ((x - x @ v[:32].T @ v[:32]) ** 2).sum(1))
