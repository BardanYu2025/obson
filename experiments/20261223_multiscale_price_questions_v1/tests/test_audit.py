import json
import numpy as np
import pytest
from src.market import extrema, thresholds, audit_side, merge, count_support
from src.queries import dimensions, addresses, corners, readout
from src.operator_check import witness


def test_pair():
    top = np.array([[101, 102], [102, 101], [101, 101]])
    base = np.array([[100, 100], [100, 100], [100, 100]])
    pos = np.tile([0, 1], (3, 1))
    a, b, impact, mix, gap = thresholds((top, base, pos))
    assert impact[:, 0].tolist() == [0, 1, 0]
    assert mix[:, 0].tolist() == [1, 1, 1]
    assert (gap == 1).all()


@pytest.mark.parametrize("side", ["high", "low"])
def test_real_algebra(side):
    g = np.random.default_rng(857)
    raw = g.integers(50, 65, size=(21, 16, 4))
    raw[:, :, 1] = raw.max(2) + g.integers(0, 4, size=(21, 16))
    raw[:, :, 2] = raw.min(2) - g.integers(0, 4, size=(21, 16))
    t, r, u = extrema(raw, side)
    out, full = audit_side(raw, side)
    x = (t, r, u)
    for size in (2, 4, 8, 16):
        x = merge(x)
        for k in range(0, 16, size):
            ref = t[:, k : k + size].copy()
            i = np.argmax(ref, axis=1)
            np.testing.assert_array_equal(x[0][:, k // size], ref.max(1))
            ref[np.arange(len(t)), i] = r[np.arange(len(t)), k + i]
            np.testing.assert_array_equal(x[1][:, k // size], ref.max(1))
        assert out[str(size)][:, 0].sum() == 21 * (32 // size - 1)
    assert full["both_wicks_far"].sum() == 0


def test_intervals():
    for n in [1, 2, 7, 14, 24]:
        assert dimensions(n)["selected"] == 2 * len(list(addresses(n)))
    assert list(addresses(5)) == [(0, 2), (1, 2), (2, 2), (3, 2), (0, 4)]


def test_width():
    assert dimensions(512)["full"] == 4073
    assert dimensions(512)["all_intervals"] == 263679


def test_readout_serializes():
    t = readout(witness(86, 16, 79), 16)
    json.dumps(t, allow_nan=False)
    assert t["raw_contrast"] < 1e-6


def test_exceptions():
    for variant in ["regular", "lower", "upper"]:
        _, y = corners(16, variant)
        assert y.tolist() == ([0] * 4 if variant == "upper" else [0, 0, 1, 0])


def test_kish():
    x = np.ones(120, dtype=bool)
    a = count_support(x, np.arange(120) % 12, np.arange(120) % 20)
    assert a["sufficient"] and a["effective"] == 20
    assert not count_support(~x, np.arange(120), np.arange(120))["sufficient"]
    json.dumps(a)
