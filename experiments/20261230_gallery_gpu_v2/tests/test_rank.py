"""Independent scalar and combinatorial checks. No real models or prices."""

from itertools import permutations
import numpy as np
import pytest
from src import grade, search, replay, cli
from src.address import PanelIndex, bank
from src.storage import materialize
from src.identity import CFG


def sample(n=141, m=20):
    p = np.array(
        ["a"] * 10 + ["b"] * (m - 10) + ["a", "b", "c"] * (n // 3) + ["b"] * (n % 3)
    )
    eight = np.stack([np.flatnonzero(p[:m] != q)[:8] for q in p[m:]])
    idx = PanelIndex(
        np.arange(m + n) * 512,
        p,
        p,
        np.arange(m),
        np.arange(n),
        np.arange(n) % 20,
        eight,
        np.asarray([(p[:m] != q).sum() for q in p[m:]]),
    )
    v = np.random.default_rng(6).normal(size=(m + n, 17)).astype("f4")
    return idx, v


def test_brute_force_and_batch_boundaries():
    idx, v = sample()
    m = idx.m
    v[m] = v[0]  # strongest match is prohibited
    v[10] = v[11] = v[0]
    r = search.rank(v, idx.products, idx.eight, "cpu")
    for j, x in enumerate(v[m:]):
        a = x.astype(float)
        u = {}
        for i, y in enumerate(v[:m]):
            if idx.products[i] == idx.products[m + j]:
                continue
            b = y.astype(float)
            u[i] = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
        order = sorted(u, key=lambda k: -u[k])[:5]
        assert list(r["top"][j]) == order
        np.testing.assert_allclose(
            r["cos"][j], [u[k] for k in order], rtol=0, atol=1e-13
        )
    np.testing.assert_allclose(
        replay.within(v, {"price": r}, "price", idx), r["cos"], atol=1e-13
    )
    r["top"][2, 0] = 0
    with pytest.raises(AssertionError):
        replay.within(v, {"price": r}, "price", idx)


def test_old_pool_has_no_vote():
    idx, v = sample()
    a = search.rank(v, idx.products, idx.eight, "cpu")
    b = search.rank(v, idx.products, idx.eight[:, ::-1], "cpu")
    for k in ("top", "cos"):
        np.testing.assert_array_equal(a[k], b[k])
    assert (a["eight"] == b["eight"][:, ::-1]).all()
    idx.eight[0, 0] = 0
    with pytest.raises(AssertionError):
        search.rank(v, idx.products, idx.eight, "cpu")


def test_no_embedding_header():
    z = np.ones((5, 4096), dtype="f4")
    z[:, 0] = 512
    x = search.content(z)
    z[:, 1:3] = [1e8, 0.0001]
    assert x.shape == (5, 4093) and np.array_equal(search.content(z), x)
    z[:, 0] = 511
    with pytest.raises(AssertionError):
        search.content(z)


@pytest.mark.parametrize("value", [0.0, np.inf, np.nan])
def test_bad_vector(value):
    idx, v = sample()
    v[0] = value
    with pytest.raises(ValueError):
        search.rank(v, idx.products, idx.eight, "cpu")


def test_earlier_product_filter():
    c = {"calendar": (np.array(["a"] * 8), np.arange(8), np.arange(8) + 512)}
    q = {"calendar": (np.array(["b"]), np.array([600]), np.array([1111]))}
    ids, block = bank(c, q)
    assert sorted(ids[0]) == list(range(8))
    q["calendar"][1][0] = 519
    with pytest.raises(AssertionError):
        bank(c, q)


def test_shuffle_identity_with_flats():
    a = [1, -1, 0, 1]
    b = [1, 0, 1, -1]

    def agree(x):
        return np.mean([0.5 if i * j == 0 else float(i == j) for i, j in zip(a, x)])

    q = np.full((2, 512, 4), 1000, dtype="i8")
    q[:, 127::128, 3] += np.asarray([a, b])
    parts, _ = grade.describe(q)
    assert parts[-1][0] @ parts[-1][1] == pytest.approx(
        agree(b) - np.mean([agree(x) for x in permutations(b)])
    )


def test_complex_and_monotone():
    x = np.full((3, 512, 4), 1000, dtype="i8")
    x[:, :, 1:3] = [1010, 990]
    x[0, ::8, 3] = np.tile([1007, 993], 32)
    x[1, :200, 3] = 1008
    assert grade.quiet(x).tolist() == [True, False, False]


@pytest.mark.parametrize(
    "problem,expected",
    [
        ("none", "pass"),
        ("poor-local", "uncertain"),
        ("lower", "lower"),
        ("flat", "below_target"),
        ("few", "low_support"),
    ],
)
def test_grading(problem, expected):
    idx, v = sample(120)
    if problem == "few":
        idx.blocks %= 3
    data = {}
    for k in cli.tags():
        x = np.zeros((120, 5, 3))
        if k in CFG["arms"]:
            x[:, 0] = [0.03, 0.04, 0.1]
            if problem == "poor-local":
                x[:, 0, 0] = -0.01
            if problem == "lower":
                x = -x
            if problem == "flat":
                x[:] = 0
        data[k] = dict(
            top=np.tile(np.arange(5), (120, 1)),
            order=x,
            old_order=x[:, 0],
            margin=np.ones(120),
        )
    stats = grade.panel(idx, data, np.arange(120))
    assert all(a["outcome"] == expected for a in stats["contrasts"].values())


def test_shortlist_indices_do_not_override_global_top():
    top = np.tile([4, 3, 2, 1, 0], (4, 1))
    ranks = {"price": {"top": top.copy()}}
    sims = {k: np.tile(np.linspace(0.9, 0.5, 5), (4, 1)) for k in cli.tags()}
    sims["873-A"][:] = 0.5
    out, extra = grade.restricted(
        ranks, sims, np.array([1, 0, 1, 0], bool), np.repeat(top[..., None], 3, axis=2)
    )
    assert out["all"]["methods"]["873-A"]["score"] == 0
    assert (extra["873-A_shortlist_place"] == 4).all()
    assert np.array_equal(top, ranks["price"]["top"])


def test_old_drift_detected():
    idx, v = sample()
    r = search.rank(v, idx.products, idx.eight, "cpu")
    old = dict(ids=idx.eight, price=r["eight"].copy())
    assert replay.aligned({"price": r}, idx, old)["price"]["switched"] == 0
    old["price"][0, 0] += 0.001
    with pytest.raises(ValueError):
        replay.aligned({"price": r}, idx, old)


def test_price_veto():
    a = np.zeros((500, 5))
    replay.verify_price(a, a)
    for k in (0, 1, 2, 3, 4):
        b = a.copy()
        b[0, k] = 1
        with pytest.raises(ValueError):
            replay.verify_price(a, b)


def test_tampered_stage(tmp_path):
    p = tmp_path / "part.npz"
    materialize(p, "a", lambda: dict(f=np.ones(5)))
    with pytest.raises(ValueError):
        materialize(p, "b", lambda: None)
    p.write_bytes(b"bad")
    with pytest.raises(ValueError):
        materialize(p, "a", lambda: None)
