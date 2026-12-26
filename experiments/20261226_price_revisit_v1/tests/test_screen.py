import importlib.util
from pathlib import Path
import numpy as np

s = importlib.util.spec_from_file_location(
    "screen", Path(__file__).resolve().parents[1] / "src/screen.py"
)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def test_both_swaps():
    q = np.array([[100, 102, 100, 100], [100, 100, 98, 100], [98, 102, 98, 102]])
    assert m.first_pair(q, [0], np.array([1])) == (0, 1)
    assert m.check(q, 0, 1) == [1, 0, 0, 1]
    w = np.column_stack([np.arange(3), q])[None]
    a = m.measure([(["a"], w, 0, 2)])
    assert a["quartets"] == a["hit"] == a["any_hit"] == 1
    assert a["wick_share"] == 1 and not a["support"]
    q[0, 0] = 102
    assert m.first_pair(q, [0], np.array([1])) is None


def test_correction():
    c = m.curved()
    assert c["uncorrected_error"] == 1 and c["corrected_error"] == 0
    assert c["linear_answer"] == [1, -1, -1, 1]
