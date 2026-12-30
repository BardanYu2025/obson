"""Boundaries, independent arithmetic and adversarial examples."""

from types import SimpleNamespace
from itertools import combinations
import numpy as np
import pytest
from src import (
    universe,
    extension,
    controls,
    interior,
    grade,
    diagnostics,
    search,
)
from src.identity import read, save


def raw():
    rng = np.random.default_rng(817)
    prices = rng.integers(70, 120, size=(3, 512, 4))
    prices[:, :, 1] = prices.max(2) + 10
    prices[:, :, 2] = prices.min(2) - 10
    return prices


def test_inside_uses_no_endpoints_and_finds_old_blind_spot():
    x = raw()
    ix = np.array([0, 6, 5, 4, 3, 2, 1, 7])
    y = x.reshape(-1, 64, 8, 4)[:, :, ix].reshape(x.shape)
    for a, b in zip(grade.describe(x)[0], grade.describe(y)[0], strict=True):
        np.testing.assert_array_equal(a, b)
    old = interior.features(x)
    new = interior.features(y)
    np.testing.assert_array_equal(old[:, :, 0], -new[:, :, 0])
    np.testing.assert_array_equal(
        old[:, :, 2], new[:, :, 2]
    )  # crossing count is time symmetric
    np.testing.assert_array_equal(old[:, :, 3:], new[:, :, 3:][:, :, ::-1])
    assert ((old != new).any((0, 1))[[0, 1, 3, 4, 5, 6]]).all()
    x[:, ::8] = 55
    x[:, 7::8] = 1111
    np.testing.assert_array_equal(interior.features(x), old)


def test_extrema_plateau_crossing_and_drawdown():
    x = np.full((1, 512, 4), 100)
    x[0, 1:7] = np.array([10, 15, 20, 15, 10, 20])[:, None]
    x[0, 9:15] = np.array([20, 20, 15, 14, 12, 10])[:, None]
    v = interior.features(x)
    np.testing.assert_allclose(v[0, 0], [0, 1, 0.2, 0, 1, 0, -1])
    np.testing.assert_allclose(v[0, 1], [1, 1, -0.6, 0, 0, 0, 0])
    np.testing.assert_allclose(v[0, 2], [0, -1, -1, 0, 0, 0, 0])


def test_all_scores_against_scalar_centering():
    x = raw()
    idx = SimpleNamespace(offsets=np.arange(3) * 512)
    tape = np.column_stack((np.arange(1536), x.reshape(-1, 4)))
    parts = grade.describe(x)[0]
    values = interior.prepare(tape, idx, parts)
    got = interior.measure(values, np.array([2]), np.array([[0, 1]]))[0]
    want = grade.matches(parts, 2, np.array([[0, 1]]))[0]
    np.testing.assert_allclose(got[:, 1:4], want)
    f = interior.features(x)
    for j in (0, 1):
        # Direct score minus expectation under a permutation of whole blocks.
        a, b = f[2], f[j]
        v = ((a * b).mean(0) - (a[:, None] * b[None, :]).mean((0, 1))) / 2
        np.testing.assert_allclose(got[j, 4:], list(v[:3]) + [v[3:].mean()], atol=1e-14)


@pytest.mark.parametrize("tag", universe.EXTRA)
def test_unrelated_rows_do_not_change_a_control(tag):
    x = raw()
    y = controls.fixed(tag, x)
    assert y.ndim == 2 and len(y) == 3
    np.testing.assert_array_equal(y[:1], controls.fixed(tag, x[:1]))
    np.testing.assert_array_equal(y[::-1], controls.fixed(tag, x[::-1]))
    altered = x.copy()
    altered[1:] *= 100
    np.testing.assert_array_equal(controls.fixed(tag, altered)[:1], y[:1])


def test_two_returns_do_not_read_before_the_window():
    z = raw()
    for previous in (True, False):
        ans = []
        for n in (8, 32, 128):
            r = z[0]
            a = []
            for j in range(0, 512, n):
                base = r[j - 1, 3] if previous and j else r[j, 0]
                a.append(np.log(r[j + n - 1, 3] / base))
            b = a - np.mean(a)
            ans.extend(b / np.linalg.norm(b))
        np.testing.assert_allclose(controls.continuous(z, previous)[0], ans, atol=1e-14)


def test_global_ids_veto_and_ties():
    v = np.ones((31, 9))
    p = np.arange(31) % 3
    lib = np.arange(1, 25, 2)
    q = np.arange(25, 31)
    top, s = extension.exhaustive(v, p, lib, q, "cpu")
    extension.validate(top, s, p, lib, q)
    for r, j in enumerate(q):
        np.testing.assert_array_equal(top[r], lib[p[lib] != p[j]][:5])
    with pytest.raises(AssertionError):
        extension.validate(top[:, ::-1], s, p, lib, q)
    with pytest.raises(AssertionError):
        extension.validate(np.zeros_like(top), s, p, lib, q)
    with pytest.raises(ValueError):
        extension.exhaustive(v, p, lib[:4], q, "cpu")


def test_compatibility_with_primary_and_full_sort():
    rng = np.random.default_rng(231)
    v = rng.normal(size=(207, 53))
    lib = np.arange(45)
    q = np.arange(45, len(v))
    p = np.arange(len(v)) % 3
    eight = np.stack([lib[p[lib] != p[i]][:8] for i in q])
    old = search.rank(v, p, eight, "cpu")
    new = extension.exhaustive(v, p, lib, q, "cpu")
    np.testing.assert_array_equal(new[0], old["top"])
    np.testing.assert_allclose(new[1], old["cos"], atol=1e-13)
    for j, r in enumerate(q):
        allowed = lib[p[lib] != p[r]]
        u = search.unit(v)
        sorted_ids = sorted(allowed, key=lambda i: -u[i].dot(u[r]))
        assert list(new[0][j]) == sorted_ids[:5]


def test_nearest_pair_uses_no_model_for_admission():
    top = np.array([[9, 4, 7, 3, 5], [3, 9, 4, 8, 1]])
    s = np.array([[0.9, 0.8, 0.7, 0.55, 0.54], [1, 0.8, 0.79, 0.4, 0.1]])
    p, near, gap = interior.selections(top, s, dict(a=s, b=-s, c=s * 0))
    np.testing.assert_array_equal(near, [[3, 4], [1, 2]])
    np.testing.assert_array_equal(p["c"], [[3, 3], [1, 4]])
    for j in (0, 1):
        assert gap[j] == min(
            abs(s[j, i] - s[j, k]) for i, k in combinations(range(5), 2)
        )
    assert (p["a"] != p["b"]).all()


def test_product_matching_dates_and_year_straddlers():
    n = 80
    idx = SimpleNamespace(
        offsets=np.arange(n) * 512,
        m=30,
        products=np.arange(n) % 3,
        blocks=np.arange(n - 30) % 14,
    )
    t = int(np.datetime64("2024-01-01", "m").astype(int))
    tape = (t + np.arange(n * 512) - 50 * 512 - 1)[:, None]
    panels, a = universe.split(idx, tape)
    x, y = panels["unseen"]
    assert x[-1] == 49 and y[0] == 51 and a["counts"]["cross_year"] == 1
    assert len(panels["main"][1]) == 50
    u, v = panels["matched_seen"], panels["matched_unseen"]
    np.testing.assert_array_equal(u[1], v[1])
    np.testing.assert_array_equal(
        np.sort(idx.products[u[0]]), np.sort(idx.products[v[0]])
    )
    assert u[0].max() < idx.m <= v[0].min()
    with pytest.raises(ValueError):
        universe.verify(idx, tape)


def test_gain_pairing_uses_same_late_rows_and_no_primary_decision():
    x = np.random.default_rng(21).normal(size=(200, 13, 3, 8))
    ids = np.arange(0, 200, 2)
    group = np.arange(200) % 13
    result = diagnostics.describe(x, ids, group)
    assert result["below_original_support"] and "outcome" not in result
    for i, (a, b) in enumerate(diagnostics.contrasts()):
        j, k = map(extension.methods().index, (a, b))
        expected = (x[ids, j] - x[ids, k]).mean(0)
        np.testing.assert_allclose(result["paired_gain"][i], expected, atol=1e-13)
    assert grade.comparisons() == [
        ("873-A", "873-A-init"),
        ("873-A", "price"),
        ("874-A", "874-A-init"),
        ("874-A", "price"),
    ]


def test_seal_cannot_silently_change(tmp_path, monkeypatch):
    idx = SimpleNamespace(products=np.arange(10))
    p = {"unseen": (np.arange(7), np.arange(7, 10))}
    save(tmp_path / "ranks.json", {})
    monkeypatch.setattr(extension, "methods", lambda: ["price"])
    monkeypatch.setattr(extension, "rows", lambda *a: np.ones((10, 5)))
    extension.extend(tmp_path, "test", {}, p, None, idx, "cpu")
    monkeypatch.setattr(
        extension, "rows", lambda *a: pytest.fail("recomputed despite receipt")
    )
    extension.extend(tmp_path, "test", {}, p, None, idx, "cpu")
    save(tmp_path / "ranks.json", dict(changed=True))
    with pytest.raises(ValueError):
        extension.extend(tmp_path, "test", {}, p, None, idx, "cpu")


def test_cannot_search_the_query_itself():
    v = np.ones((9, 2))
    with pytest.raises(ValueError):
        extension.exhaustive(v, np.arange(9), np.arange(6), np.arange(5, 9), "cpu")
    with pytest.raises(ValueError):
        extension.exhaustive(v, np.zeros(9), np.arange(6), np.arange(6, 9), "cpu")


def test_arithmetic_control_gate_is_not_a_model_decision():
    from src.identity import ROOT

    values = read(ROOT / "configs/price_replay.json")
    x = dict(methods=list(universe.EXTRA), panels=dict(main={}))
    for i, name in enumerate(["all", "complex"]):
        x["panels"]["main"][name] = dict(
            means=[[[values[k][i] / 100]] for k in universe.EXTRA]
        )
    assert max(diagnostics.check_arithmetic(x).values()) < 1e-11
    x["panels"]["main"]["complex"]["means"][0][0][0] += 0.0001
    with pytest.raises(ValueError):
        diagnostics.check_arithmetic(x)
