import numpy as np
import pytest
import torch
from src.data import Windows, quotes
from src.evaluate import linear, match_prior, solve
from src.features import features
from src.identity import CFG
from src.questions import (
    Boards,
    board_counts,
    compose,
    decide,
    paired,
    questions,
    summary,
)


def fixture(n=120):
    g = np.random.default_rng(982)
    q = g.integers(90, 115, (n, 512, 4)).astype(float)
    q[:, :, 1] = q.max(-1) + 1
    q[:, :, 2] = q.min(-1) - 1
    p = np.asarray((["AP", "a", "IM", "b", "au", "c"] * (n // 6)))
    return Windows(p, np.arange(n), np.arange(n) * 1440 * 28, q, np.ones(n))


def test_adjacent_prices_and_header():
    w = fixture(12)
    z = np.random.default_rng(1).normal(size=(12, 4096)).astype("f")
    before = z.copy()
    for name in ["previous", "field", "raw"]:
        x = features(name, z, w, None, "cpu")
        assert not x[:, 2048:].any()
        v = x[:, :2048].reshape(12, 512, 4)
        expected, scale, _ = quotes(w)
        if name == "field":
            denom = w.price[:, :-1]
        elif name == "previous":
            denom = w.price[:, :-1, 3:4]
        else:
            denom = w.price[:, :1, :1]
        np.testing.assert_allclose(
            v[:, 1:] * scale[:, None, None],
            np.log(w.price[:, 1:] / denom) * 1e4,
            atol=0.0005,
            rtol=2e-6,
        )
        torch.testing.assert_close(v[:, 0], expected.float()[:, 0])
    x = features("original", z, w, None, "cpu")
    assert x.untyped_storage().nbytes() == x.numel() * 4 and not x.requires_grad
    z[:, :3] = np.nan
    w.price[:] = np.nan
    torch.testing.assert_close(
        x, features("original", z, w, None, "cpu"), rtol=0, atol=0
    )
    np.testing.assert_array_equal(x, before[:, 3:])


def test_boards_and_previous_columns():
    t = np.random.default_rng(0).integers(-1, 2, (21, 3, 8, 8))
    p = np.random.default_rng(1).integers(-2, 3, t.shape)
    board = Boards(t)
    rows = board.stats(p)
    for i in range(3):
        np.testing.assert_allclose(rows[:, i, 4:8], board_counts(t[:, i], p[:, i]))
    prev = np.pad(rows[:, :, :8], ((0, 0), (0, 0), (4, 0)))
    assert match_prior(rows, prev) == 0
    prev[0, 2, 4] += 1
    with pytest.raises(ValueError):
        match_prior(rows, prev)
    with pytest.raises(FloatingPointError):
        board.stats(p * np.nan)


def test_single_board_ties_and_signs():
    t = np.zeros((2, 3, 8, 8))
    t[0, :, :2, :2] = [[1, -1], [-1, 1]]
    b = Boards(t)
    assert b.count.sum() == 3
    r = summary(b.stats(t + 3))
    assert r["four"] == 0 and r["separable"] == r["ordering"] == 1
    assert r["hard_negative"] == 0 and r["hard_positive"] == 1
    r = summary(b.stats(t * 0))
    assert r["four"] == r["separable"] == 0 and r["ordering"] == 0.5
    assert summary(Boards(-t).stats(-t))["four"] == 1
    assert summary(Boards(t * 0).stats(t))["four"] is None


def test_endpoints_cannot_move_the_ridge():
    w = fixture(60)
    y, p = questions(w)
    np.testing.assert_array_equal(np.sign(compose(p.reshape(-1, 3, 24))), y)
    x = torch.randn(60, 11)

    def predictions(parts):
        coef, _ = solve(x, torch.tensor(y.reshape(60, 192)), torch.tensor(parts))
        return linear(coef, x)

    a, b = predictions(p), predictions(-p)
    np.testing.assert_array_equal(a["ridge"], b["ridge"])
    assert not np.array_equal(a["endpoints"], b["endpoints"])


def test_method_and_representation_are_different():
    w = fixture()
    t = np.tile([[1, -1], [-1, 1]], (len(w), 3, 4, 4))
    b = Boards(t)
    good, bad = b.stats(t), b.stats(-t)
    rows = {name + "-min": good for name in CFG["representations"]}
    rows.update({"trained-ridge": bad, "trained-mean": bad})
    for result in decide(rows, w).values():
        assert result["read"] and not result["representation"]
    rows["raw-min"] = bad
    rows["trained-mean"] = good
    for result in decide(rows, w).values():
        assert not result["read"] and not result["representation"]
    empty = np.zeros_like(good)
    assert not paired(empty, empty, w.blocks)["supported"]


def test_learned_features_do_not_see_quotes_or_header(monkeypatch):
    from src import features as feat

    z = np.random.default_rng(3).normal(size=(20, 4096)).astype("f")

    def guarded_write(r, p):
        assert not r[:, :3].any()
        return torch.cat((r[:, :3], r[:, 3:] + 1), 1)

    monkeypatch.setattr(feat, "write_record", guarded_write)
    a = feat.features("trained", z, None, (), torch.device("cpu"))
    z[:, :3] = 1e9
    torch.testing.assert_close(
        a, feat.features("trained", z, None, (), torch.device("cpu")), rtol=0, atol=0
    )


def test_saved_write_is_reversible_and_frozen():
    from src.writer import orth, recover_record, write_record

    gen = torch.Generator().manual_seed(77)
    z = torch.randn(60, 24, generator=gen)
    z[:, :3] = torch.tensor([512.0, 10.0, 2.0])
    spec = (
        torch.zeros(21, dtype=torch.float64),
        torch.tensor(1.0),
        [
            (
                orth(torch.randn(21, 21, generator=gen)),
                torch.randn(21, generator=gen).double(),
            )
            for _ in range(2)
        ],
    )
    saved = write_record(z, spec)
    restored = recover_record(saved.clone(), spec)
    assert torch.equal(saved[:, :3], z[:, :3])
    assert (restored - z).norm() / z[:, 3:].norm() < 1e-6
