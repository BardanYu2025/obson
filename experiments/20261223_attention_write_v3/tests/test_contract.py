import json
import numpy as np
import pytest
from src.interaction import move, increment, solve
from src.panels import rolling, local, counterexamples, relation


@pytest.mark.parametrize("mode", ["signed", "bounded"])
def test_single(mode):
    x = np.array([[1.0, 2.0, 1.0]])
    np.testing.assert_array_equal(move(x, mode), x)
    assert local(1, 1.0, 902, mode)["minimum"] == 1


@pytest.mark.parametrize("mode", ["signed", "bounded"])
def test_finite(mode):
    for n in (2, 3, 8):
        f = local(n, 2.0, 903, mode)
        assert (
            f["error"] < 1e-10
            and f["reverse"] < 1e-10
            and 0.25 <= f["minimum"] <= f["maximum"] <= 1.75
        )
        json.dumps(f)


@pytest.mark.parametrize("mode", ["signed", "bounded"])
def test_roundtrip(mode):
    r = rolling(85, 11, mode)
    assert r["windows"] == 12 and r["fp64_bp"] < 1e-7
    json.dumps(r)
    x = np.array([[3.0, -1.0], [0.5, 1.0]])
    assert np.linalg.norm(increment(x, mode)[0][0]) > 0
    np.testing.assert_allclose(solve(move(x, mode), mode)[0], x, atol=1e-10)


@pytest.mark.parametrize("mode", ["signed", "bounded"])
def test_limits(mode):
    x = counterexamples(mode)
    assert x["uniform"] == 0 and x["equivariance"] < 1e-10
    json.dumps(x)
    assert relation(7, 0.8, mode, True)["margin"] > 0


def test_duplication():
    a, b = [relation(n, 0.9, "signed") for n in [9, 26]]
    assert a["margin"] == pytest.approx(b["margin"], abs=1e-12)


def test_unknown():
    with pytest.raises(AssertionError):
        increment(np.zeros((3, 4)), "invalid")


@pytest.mark.parametrize("mode", ["signed", "bounded"])
def test_saturated_autodiff(mode):
    from src.interaction import derivatives

    y = np.array([[850.0, 0.0], [-850.0, 0.0], [800.0, 0.0]])
    z = derivatives(y, mode)
    assert z["error"] < 1.0e-9
    assert 0.25 <= z["minimum"] <= z["maximum"] <= 1.75
    json.dumps(z, allow_nan=False)


def test_formula_floor():
    from src.limits import protected

    assert protected(counterexamples("bounded"))
    assert not protected(counterexamples("signed"))


def test_readback():
    from src.limits import readback

    v = readback(92, "bounded", 8)
    assert v["min_margin"] > 0 and v["all_manual_deactivated"] == 0
    json.dumps(v, allow_nan=False)
