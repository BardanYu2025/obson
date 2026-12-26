import importlib.util
from pathlib import Path
import numpy as np

s = importlib.util.spec_from_file_location(
    "audit", Path(__file__).resolve().parents[1] / "src/audit.py"
)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def test_balance():
    a = np.array([1, 1, -1, -1, 1, 1, 0, 1])
    b = np.array([1, -1, 1, -1, -1, 1, -1, 1])
    idx = np.array([0] * 5 + [1] * 3)
    y = 3 * a + 7 * b + 1
    v, ids, g, r = m.grouped(idx, [idx], a, b, [y, y + 2 * a * b], 2)
    assert ids.tolist() == [0] and g == 1 and r == 5
    np.testing.assert_equal(v, [[0, 4]])


def test_inverse_and_counterexample():
    ans = m.algebra()
    assert ans["distance_after"] >= 2 and ans["distance_before"] < 1e-6
    assert [pair[1] for pair in ans["quartet"]] == [1, -1, -1, 1]


def test_null_and_eligibility():
    bad = {"supported": False}
    good = {"supported": True, "passed": True, "mean": [1]}
    assert m.screen(good, bad) == "insufficient"
    assert m.screen(good, dict(good, mean=[-1])) == "stop"
    assert m.screen(good, good) == "candidate_only"
    assert m.screen(good, dict(good, passed=False)) == "stop"
