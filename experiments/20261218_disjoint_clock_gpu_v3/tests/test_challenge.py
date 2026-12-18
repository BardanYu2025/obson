"""Falsification tests for the two additional controls, using synthetic data only."""

import numpy as np
import torch
from src.challenge import EDGE_IX, edge_scores, excess, neighbours, validate_challenge
from src.core import Memory, contexts, visible
from src.evaluate import null_witness
from src.identity import CFG
from src.order import order_scores
from src.questions import PHASE, event
from src.readout import indices, rolling
from src.train import ARMS


def histories(n=8):
    rows = np.zeros((n, 4), dtype="i8")
    rows[:, 3] = np.arange(n) // 2
    p = {k: rows for k in ("single", "turn", "pairs", "opposite")}
    p["offday"] = np.arange(n) ^ 1
    return p


def test_price_free_template_and_actual_null():
    p = histories()
    template = np.arange(16, dtype=float)[None, :, None]
    views = {
        (a, b): np.tile(template * (1 + a + b), (8, 1, 1))
        for a in (0, 1)
        for b in (0, 1, 2)
    }
    assert order_scores(views, p)[0]["local"]["score"] == 1
    assert all(x["score"] == 0.5 for x in excess(views, p)[0].values())
    for seed in CFG["seeds"]:
        torch.manual_seed(seed)
        assert set(null_witness(Memory())["corrected"].values()) == {0.5}
    alternating = np.where(np.arange(8) % 2 == 0, 1, -1)[:, None, None]
    for sign in (-1, 1):
        noisy = {
            (s, i): x + alternating * (sign if s else 1) * template / 16
            for (s, i), x in views.items()
        }
        assert all(a["score"] == (1 + sign) / 2 for a in excess(noisy, p)[0].values())


def test_pairs_do_not_cross_products_or_blocks():
    p = histories()
    p["opposite"][:, 2] = [0, 1, 1, 1, 2, 2, 3, 1]
    np.testing.assert_array_equal(
        neighbours(p["opposite"]), [-1, -1, 3, 2, 5, 4, -1, -1]
    )
    assert not excess({}, dict(opposite=np.array([[1, 2, 3, 4]])), within_only=True)[0]


def test_how_often_are_inputs_really_different():
    rng = np.random.default_rng(19)
    prices = rng.normal(size=(2, 575, 4)).astype("f4")
    window = torch.from_numpy(rolling(prices))
    context = contexts(
        visible(window, torch.ones(window.shape[:2], dtype=torch.bool))
    ).numpy()

    def changes(addresses):
        values = indices(context, np.tile(addresses, (2, 1))).reshape(2, 64, -1, 2, 35)
        return np.any(values[:, 1:] != values[:, :-1], axis=(0, 3, 4))

    assert np.argwhere(changes(PHASE)).tolist() == [[62, 0]]
    at_edge = changes(EDGE_IX)
    assert at_edge[:31, 0].all() and at_edge[32:, 1].all()
    assert not at_edge[31:, 0].any() and not at_edge[:32, 1].any()


def test_correct_physical_ages_and_denominators():
    p = histories()
    truth = np.array([[1, -1], [-1, 1], [0, 0], [0, 0]] * 2)
    r = np.zeros((8, 575, 4))
    r[:, [510, 64], 1] = truth
    r[:, [511, 65], 1] = -truth
    uv = indices(rolling(r)[:, :, 1], np.tile(EDGE_IX, (8, 1))).reshape(8, 64, 2, 2)
    assert np.all(event(uv) == truth[:, None, :])
    uv[2, 31, 0] = [1, -1]
    uv[2, 32, 0] = [1, -1]  # outside fresh band
    uv[6, 31, 1] = [1, -1]  # outside leaving band
    score = edge_scores(uv, truth, p)
    assert score["fresh"]["false"]["hits"] == 1
    assert score["leaving"]["false"]["hits"] == 0
    assert score["leaving"]["false"]["n"] == 4 * 32
    assert score["leaving"]["turn"]["score"] == 1.0
    assert score["fresh"]["turn"]["score"] < 1


def test_null_has_no_attribution(monkeypatch):
    monkeypatch.setitem(CFG, "resamples", 200)
    p = histories()

    def item():
        return dict(score=0.5, influence=[0.0] * 4)

    x = dict(
        challenge={
            k + "_" + j: item() for k in ("within", "clock") for j in ("full", "local")
        },
        edges={key: dict(turn=item(), false=item()) for key in ("fresh", "leaving")},
    )
    reports = {str(seed): {k: x for k in (*ARMS, "zero")} for seed in CFG["seeds"]}
    out = validate_challenge(reports, p)
    assert len(out["simultaneous"]) == 28 and not out["supported"]
    assert not any(any(a.values()) for a in out["checks"].values())
