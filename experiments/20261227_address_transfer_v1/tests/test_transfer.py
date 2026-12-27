import numpy as np
import torch
from src.measure import context, relative, quartet, count4
from src.market import raw, margins
from src.artificial import charts, fit, make_space, actual, lift, pair_data
from src.short import features, Model, gen


def test_logic_stricter_than_relation():
    s = np.array([[[1, 1], [-1, 1], [1, -1], [-1, -1]]])
    t = count4(s, -s)
    assert t["all_four"] == 1 and t["strict"] == 0


def two_segments():
    q = np.full((1, 512, 4), 100, dtype="i8")
    for n in (0, 384):
        q[0, n + 2, 1] = 105
        q[0, n + 5, 2] = 94
    return q


def test_single_wicks_and_address():
    q = two_segments()
    r = quartet(q, raw)
    assert r["oracle"]["strict"] == 1
    assert r["close"]["all_four"] == r["wrong_address"]["strict"] == 0
    assert np.isclose(margins(q)[0], 1e4 * np.log(105 / 100))
    assert quartet(q, lambda a: raw(relative(a)))["oracle"]["strict"] == 1


def test_context_uses_both_references():
    q = two_segments()
    q[0, -3, 1:3] = [102, 97]
    r = context(q, raw(q))
    for key in ("8_high", "8_low", "64_high", "64_low"):
        assert r[key]["pairs"] == r[key]["close_no_flip"] == 1
        assert r[key]["both"]["oracle"] == 1 and r[key]["hard_both"]["close"] == 0


def test_fit_sees_no_outer_bars():
    q = charts(np.random.default_rng(26), 4, True)
    x, y = pair_data(q)
    q[:, :128] *= 2
    q[:, 384:] *= 3
    x1, y1 = pair_data(q)
    torch.testing.assert_close(x, x1, atol=1e-7, rtol=1e-7)
    assert torch.equal(y, y1)
    w, _ = fit(x, y)
    assert w.shape == (4, 2) and not w.requires_grad


def test_synthetic_orthogonal_write():
    torch.set_num_threads(1)
    u, m = make_space(341)
    h = lift(torch.randn(1, 512, 4, dtype=torch.float64), u)
    c, r = actual(h, m)
    assert c.shape == (1, 4093)
    torch.testing.assert_close(r, h, rtol=1e-10, atol=1e-10)


def test_short_read():
    torch.set_num_threads(1)
    torch.manual_seed(331)
    d = features(Model().eval(), gen(3, 1101))
    assert set(d) == {"raw", "before", "unpack", "3", "6", "decoded"}
    assert d["unpack"].shape == (3, 32, 32)
    assert not any(z.requires_grad for z in d.values())


def test_grid_requires_both_sides():
    q = two_segments()
    q[0, 384:392] = 100
    q[0, 128 - 4, 1] = 101
    q[0, -2, 1] = 103
    r = context(q, raw(q))["8_high"]
    assert r["grids"] == r["one_positive"] == r["grid_hit"]["oracle"] == 1
    assert r["grid_hit"]["close"] == 0
