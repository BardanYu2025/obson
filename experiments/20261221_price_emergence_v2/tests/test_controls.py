import numpy as np
import hashlib
import json
from pathlib import Path
from src.market import as_scores, adverse, reference, exam
from src.control import bootstrap, triplets


def test_bound():
    v = np.ones((10, 8))
    v[1::2, 5] = -1
    x = as_scores(v)
    assert x[:, 6].mean() == 0.75 and x[:, 5].sum() == 5
    x[0, 1:5] = np.nan
    a = adverse(x, np.arange(10) > 0)
    assert np.all(a[0] == [1, 0, 1, 1, -1, 0, 1]) and np.isnan(x[0, 1])
    assert np.array_equal(a[1:], x[1:])
    b = bootstrap(a, np.arange(10) // 2, lambda v: v)
    assert b["effective"] == 5


def test_missing_does_not_contaminate():
    m = np.empty(512 * 12, dtype=[("m", "<i4"), ("x", "<f8", 7)])
    m["m"] = np.arange(len(m))
    m["x"] = np.exp(np.random.default_rng(24).normal(size=m["x"].shape) * 0.001)
    ids = np.zeros(6, dtype=int)
    start = np.arange(6) * 512
    a, b = reference(m, start, ids, 3)
    assert np.isfinite(a[:48]).all() and np.isnan(a[48:]).all()
    u, count = exam(m, start + 512 * 6, ids, a, b)
    assert u.shape == (2, 8) and count == 0 and np.isfinite(u).all()
    r, count = exam(m, start + 512 * 6, np.array([0, 0, 0, 2, 2, 2]), a, b)
    assert count == 3 * 64
    assert np.allclose(r[0], u[0])
    assert np.allclose(r[1, [0, 1, 5, 6]], u[1, [0, 1, 5, 6]])
    assert np.isnan(r[1, [2, 3, 4, 7]]).all()
    assert np.array_equal(triplets(start, ids, ids, ids), np.arange(6).reshape(2, 3))


def test_seal():
    p = Path(__file__).resolve().parents[1]
    if (p / "release.json").is_file():
        for f, h in json.loads((p / "release.json").read_text())["files"].items():
            assert hashlib.sha256((p / f).read_bytes()).hexdigest() == h
