import numpy as np
from src.ask import order, mark, match, positions, snippets, ask
from src.codec import D, N, NAMES, scale, pack, restore, write, read, coordinates
from src.study import windows, minute


def source():
    g = np.random.default_rng(4)
    y = g.integers(1, 1000, size=(5, N, 4))
    y[:, :, 1] = y.max(2)
    y[:, :, 2] = np.minimum(y[:, :, 2], np.minimum(y[:, :, 0], y[:, :, 3]))
    y += 3 * 2**24
    return y, np.eye(256, D)


def test_no_late_access():
    b, v = source()
    x, w = scale(b)
    for mode in NAMES[:2]:
        h = write(x, v, mode)
        z = pack(x, w, h, v, mode)
        assert h.shape == (len(b), 32) and h.nbytes == len(b) * 128
        broken = z.copy()
        broken[:, 32:] = np.nan
        assert np.array_equal(read(broken[:, :32], v, mode), read(h, v, mode))
        y, leak = restore(z, v, mode)
        assert leak == 0 and np.array_equal(np.rint(y), b)


def test_residual_cannot_cancel_selected():
    b, v = source()
    x, w = scale(b)
    for mode in NAMES[:2]:
        h = write(x, v, mode)
        z = pack(x, w, h, v, mode)
        changed = z.copy()
        changed[:, 36 : 36 + D] += read(h, v, mode) * 7
        y, _ = restore(changed, v, mode)
        np.testing.assert_array_equal(np.rint(y), b)
        changed[:, :24] = 0
        y, _ = restore(changed, v, mode)
        assert not np.array_equal(np.rint(y), b)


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
