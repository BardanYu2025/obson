import ast
from pathlib import Path
import numpy as np
import pytest
from src import standalone as m
from src import heldout as e


def test_numpy_only_payload_and_sources():
    tree = ast.parse(Path(m.__file__).read_text())
    assert [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ] == ["numpy"]
    assert not any(isinstance(node, ast.ImportFrom) for node in ast.walk(tree))
    z = np.ones((4, 4096), dtype="f4")
    a = m.payload(z)
    z[:, :3] = np.nan
    np.testing.assert_array_equal(m.payload(z), a)
    assert not np.shares_memory(z, a)
    with pytest.raises(ValueError):
        m.payload(z[:, 3:])


def test_independent_agrees_with_primal_and_ignores_permutation():
    rng = np.random.default_rng(530)
    x = rng.normal(size=(61, 13))
    y = rng.normal(size=(61, 3))
    t = rng.random(61)
    w, _ = m.ridge(x, y, t)
    h = np.column_stack((x, np.ones(len(x))))
    c = t[:, None] / t.sum()
    lam = m.REG * np.sum(c * (x - np.sum(c * x, axis=0)) ** 2) / len(x)
    p = np.diag([lam] * 13 + [0.0])
    primal = np.linalg.solve(h.T @ (c * h) + p, h.T @ (c * y))
    np.testing.assert_allclose(w, primal, rtol=1e-8, atol=1e-10)
    reorder = rng.permutation(len(x))
    w2, _ = m.ridge(x[reorder], y[reorder], t[reorder])
    np.testing.assert_allclose(w, w2, atol=1e-10)
    with pytest.raises(ValueError):
        m.ridge(x * 0, y, t)


def test_cross_product_pool_uses_no_query_answer():
    rng = np.random.default_rng(330)
    a = rng.random((160, 3))
    a[80:, 0] *= -1
    p = np.array(["A", "B"] * 80)
    u = a[[1, 100]]
    ix, _ = m.pool(a, u, p, np.array(["A", "B"]))
    assert (p[ix[0]] == "B").all() and (p[ix[1]] == "A").all()
    assert (ix[0] < 80).all() and (ix[1] >= 80).all()
    q = np.full((2, 512, 4), 100.0)
    q[:, 300, 1] = 104
    q[:, 99, 2] = 98
    q[:, -1, 3] = 101
    q[:, -1, 1] = 101
    z = q.copy()
    z[:, [99, 300], :] = z[:, [300, 99], :]
    np.testing.assert_array_equal(m.quotes(q)["summary"], m.quotes(z)["summary"])
    np.testing.assert_array_equal(m.order(q[:, :, 1:3]), [1, 1])
    np.testing.assert_array_equal(m.order(z[:, :, 1:3]), [-1, -1])
    z[:, 10, 1] = 104
    assert not m.order(z[:, :, 1:3]).any()


def test_geometry_rotation_ties_and_relevance():
    rng = np.random.default_rng(82)
    x = rng.normal(size=(12, 8))
    y = rng.normal(size=(6, 8))
    ids = np.tile(np.arange(6), (12, 1))
    rot = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    a = m.cosine(m.unit(y), x, ids)
    b = m.cosine(m.unit(y @ rot), x @ rot, ids)
    np.testing.assert_allclose(a, b, atol=2e-14)
    q = np.array([1, -1, 1, 1, 0])
    tags = np.array([[1, -1, 0]] * 3 + [[1, 1, 1]] * 2)
    sim = np.array([[0.9, 0.2, 1], [0.9, 0.2, 1], [0.5, 0.5, 1], [1, 1, 1], [0, 0, 0]])
    np.testing.assert_allclose(
        m.auc(sim, q, tags), [1, 0, 0.5, np.nan, np.nan], equal_nan=True
    )


def test_direct_probe_not_using_trend_or_raw_metadata():
    rng = np.random.default_rng(28)

    def make(n):
        y = np.tile([1, -1, 1, -1], n)
        r = np.tile([1, 1, -1, -1], n)
        x = np.column_stack([y, r, rng.normal(size=(len(y), 12))])
        return x, y, m.cells(r, y)

    x, y, g = make(120)
    w, _ = m.fit_probes(x, y, g, rng.normal(size=(len(y), 8)))
    a, z, h = make(80)
    scores = m.apply_probe(a, w)
    assert (np.sign(scores[:, 0]) == z).all()
    perm = np.random.default_rng(m.SEED).permutation(len(x))
    control, _ = m.ridge(x[perm], y[:, None], np.ones(len(y)))
    np.testing.assert_allclose(w[:, 1], control[:, 0], atol=1e-10)
    assert not np.allclose(w[:, 0], w[:, 1])
    # Unequal cell prevalence makes direction look good, balanced scoring must undo it.
    index = np.repeat(np.arange(len(z)), np.where(z == a[:, 1], 7, 1))
    trend = a[index, 1] == z[index]
    blocks = (index // 4) % 20
    res = e.paired(
        {
            "content": np.ones(len(index)),
            "trend": trend,
            "chance": np.full(len(index), 0.5),
        },
        h[index],
        blocks,
    )
    assert trend.mean() == 0.875 and res["rates"]["trend"] == 0.5
    assert e.verdict(res, ["trend"]) == "incremental"
    assert e.verdict(dict(res, effective=[8] * 4), ["trend"]) == "unqualified"
    assert e.verdict(dict(res, rates={}), ["trend"]) == "unqualified"


def test_content_and_geometry_ignore_other_sources():
    rng = np.random.default_rng(901)
    q = np.ones((4, 512, 4)) * 100
    z = rng.standard_normal((4, 4096)).astype("f4")
    x = m.payload(z)
    ids = np.tile(np.arange(4), (4, 1))
    model = object.__new__(e.External)

    class Panel:
        candidates = ids

    def compute(xzero, prices, read):
        model.panel = Panel()
        model.out = {}
        model.at = 0
        model.add(slice(0, 4), z, xzero, prices, {"unpack": read, "decoded": read})
        return [
            model.out[k][0]
            for k in (
                "scores_content",
                "cos_content",
                "bounded_content",
                "full_content",
            )
        ]

    d = dict(content=4093, initial=4093, raw=2048, close=512, summary=3)
    model.weights = {"w_" + k: rng.normal(size=(n + 1, 10)) for k, n in d.items()}
    d.update(unordered=2048, endpoints=5)
    model.weights.update(
        {"cap_" + k: rng.normal(size=(n + 1, 19)) for k, n in d.items()}
    )
    model.labels = np.array([1, -1, 1, -1])
    model.q_prod = np.array(["A"] * 4)
    model.r_prod = np.array(["B"] * 4)
    model.r_fraction = np.array([0.5, 0.3, -0.2, -0.5])
    model.r_sign = np.array([1, 1, -1, -1])
    model.bank = {k: m.unit(rng.normal(size=(4, n))) for k, n in d.items()}
    first = compute(z, q, q[:, :, 1:3])
    z[:, :3] = 0
    second = compute(
        z * 2, q * rng.uniform(0.99, 1.01, q.shape), rng.random((4, 512, 2))
    )
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    Panel.candidates = np.tile(np.arange(3, -1, -1), (4, 1))
    model.weights["w_content"] *= 0
    model.weights["cap_content"] *= 0
    third = compute(z, q, q[:, :, 1:3])
    np.testing.assert_array_equal(first[-1], third[-1])
    assert not np.array_equal(first[1], third[1])
    np.testing.assert_array_equal(x, m.payload(z))


def test_context_matches_price_control():
    rng = np.random.default_rng(5)
    q = rng.uniform(20, 30, (60, 512, 4))
    from src.trials import grid

    actual = m.cross(m.levels(m.quotes(q)["raw"]))
    np.testing.assert_array_equal(actual, grid(q[:, :, 1:3], 8))
