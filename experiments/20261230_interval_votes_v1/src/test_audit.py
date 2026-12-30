import numpy as np
import audit as s
from types import SimpleNamespace


def test_projection_and_votes():
    rng = np.random.default_rng(34)
    x = rng.integers(9, 13, size=(13, 12))
    x[0] = 9
    q = np.arange(4)
    ids = rng.integers(4, len(x), size=(4, 5))
    lags = (1, 2, 4, 8)
    factor = s.additive_factor(x.shape[1], lags)
    pro, n = s.projection(x, factor, lags)
    D = np.eye(12)
    B = np.vstack([(D[h:] - D[:-h]) / np.sqrt((12 - h) * len(lags)) for h in lags])
    Y = np.hstack([s.raw_edges(x, h) / np.sqrt((12 - h) * len(lags)) for h in lags])
    fitted = (B @ np.linalg.lstsq(B, Y.T, rcond=None)[0]).T
    np.testing.assert_allclose(fitted @ fitted.T, pro @ pro.T, atol=1e-13)
    np.testing.assert_allclose(n, (Y**2).sum(1))
    np.testing.assert_allclose((Y - fitted) @ B, 0, atol=1e-13)
    np.testing.assert_allclose(
        s.edge_scores(x, q, ids, lags), s.cosine_at(s.norm(Y), q, ids), atol=1e-13
    )
    np.testing.assert_array_equal(
        s.edge_scores(x, q, ids, lags), s.edge_scores(x**2, q, ids, lags)
    )
    np.testing.assert_array_equal(
        s.edge_scores(-x, q, ids, lags), s.edge_scores(x, q, ids, lags)
    )


def test_average_rank():
    a = np.array([[9, 3, 6, 3, 4], [1, 1, 1, 1, 1]])
    truth = np.sign(a[:, :, None] - a[:, None, :]).sum(2) / 2
    np.testing.assert_array_equal(s.average_rank(a), truth)
    np.testing.assert_array_equal(s.average_rank(-a), -truth)


def test_price_sequence():
    a = np.arange(512)
    x = np.array([a, 2 * a + 1, a[::-1], np.zeros_like(a)])
    y = s.edge_scores(x, np.array([0]), np.arange(4)[None])
    np.testing.assert_allclose(y, [[1, 1, -1, 0]])
    assert sum(512 - h for h in s.LAGS) == 4097
    # A strictly monotone response on spans 1, 1 and 2 cannot be an additive difference.
    f = s.additive_factor(3, (1, 2))
    pro, den = s.projection(np.arange(3)[None], f, (1, 2))
    assert (pro * pro).sum() < den[0]


def test_same_candidates():
    x = np.array([[4, 3, 2, 1, 0], [4, 3, 2, 1, 0]])
    v = np.array([[1.0, 0.92, 0.91, 0.80, 0.20], [0.98, 0.8, 0.7, 0.6, 0.59]])
    z = np.zeros_like(v)
    y, p, g = s.selections(x, v, {"fixed": v, "tie": z})
    np.testing.assert_array_equal(y["fixed"], [[4, 3], [4, 1]])
    np.testing.assert_array_equal(y["tie"], [[0, 2], [0, 0]])
    np.testing.assert_allclose(g, 0.01)


def test_interval_and_short_sample():
    z = np.repeat(np.array([0, 1]), [8, 5])
    eff, ci = s.intervals(z, [np.ones(len(z)), np.zeros(len(z))])
    assert 1 < eff < 2
    np.testing.assert_allclose(ci, [[1.0, 0.0], [1.0, 0.0]])
    y = {
        k: np.ones((len(z), 2, 8))
        for k in ["votes", "873-A", "874-A", "price", "projection", "ranks", "excluded"]
    }
    assert not s.stats(y, np.ones(len(z), bool), z)["meets_numeric_conditions"]


def test_mixed_methods():
    # Full mock panel through ranking, relative order, interior, and paired stats.
    rng = np.random.default_rng(544)
    q = np.arange(5, 11)
    o = np.arange(11) * 512
    tape = np.zeros((11 * 512, 5), dtype="i8")
    tape[:, 0] = np.arange(len(tape))
    tape[:, 1:] = rng.integers(100, 130, size=(len(tape), 4))
    tape[:, 1:] = np.sort(tape[:, 1:], axis=1)[:, [1, 3, 0, 2]]
    idx = SimpleNamespace(offsets=o, m=5, blocks=np.arange(6), products=np.arange(11))
    ids = np.broadcast_to(np.arange(5), (6, 5))
    cos = np.tile(np.linspace(0.9, 0.1, 5), (6, 1))
    v, calm = s.utility(tape, idx)
    suite = ["price", "873-A", "874-A"]
    feats = s.measure(v, q, ids)
    near = s.selections(ids, cos, {"price": cos})[1]
    pick = np.column_stack([ids[:, 0], ids[:, 0], near[:, 0]])
    r = dict(
        main_query=q,
        main_library=np.arange(5),
        main_shortlist_cos=np.stack([cos] * 3, 1),
        main_near=near,
        main_selected=np.stack([pick] * 3, 1),
        main_by_query=np.stack([feats[np.arange(6)[:, None], pick]] * 3, 1),
    )
    calm[5:8] = True
    x = tape[:, 4].reshape(11, -1)
    pro, _ = s.projection(x, s.additive_factor(512, s.LAGS))
    a = s.panel(
        "main",
        tape,
        idx,
        r,
        suite,
        ids,
        cos,
        x,
        s.norm(pro),
        s.norm(s.average_rank(x)),
        v,
        calm,
    )
    assert a["all"]["n"] == 6
    assert not a["complex"]["meets_numeric_conditions"]
