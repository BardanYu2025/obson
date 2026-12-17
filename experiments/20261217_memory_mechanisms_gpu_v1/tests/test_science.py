"""Independent arithmetic checks on synthetic data only."""

import numpy as np
import pytest
import torch
from src.calendar import trading_calendar
from src.relative import relative, restore
from src.model import truth, change, bands, Tasks, project
from src.readout import uv, thin, calibrated, encode, pair_inputs, pair_ix, price_error
from src.questions import event, OBS, PHASE, TURN, synthetic, direction, contrast
from src.statistics import repeated, balanced, matched, intervals
from src.identity import CFG
from src.panel import exposure


def test_exchange_day():
    # Friday evening and Saturday early morning both belong to Monday.
    assert trading_calendar(
        np.array([1260, 1440 + 90, 3 * 1440 + 540]), np.array([0, 3]), np.array([3, 4])
    )[0].tolist() == [3, 3, 3]


def quotes(n):
    rng = np.random.default_rng(99)
    c = 3000 + rng.integers(-3, 4, size=(n, 576)).cumsum(1)
    o = c + rng.integers(-4, 5, c.shape)
    return np.stack([o, np.maximum(o, c) + 3, np.minimum(o, c) - 1, c], -1).astype(
        float
    )


def test_shifted_delta_and_historical_addresses():
    q = quotes(6)
    x = relative(q)
    np.testing.assert_allclose(restore(x, q[:, 0, 0]), q)
    odd = q.copy()
    odd[:, 0, 2] = odd[:, 0, 1] + 1
    with pytest.raises(ValueError):
        relative(odd)
    t = torch.from_numpy(relative(q[:, :512]))
    v = torch.from_numpy(relative(q[:, 1:513]))
    torch.testing.assert_close(change(t, v), truth(v).sum(1) - truth(t).sum(1))
    r = x[:, :, 0] + x[:, :, 1]
    np.testing.assert_array_equal(direction(r), np.sign(q[:, 31:, 3] - q[:, :-31, 3]))
    for j in range(64):
        returns = relative(q[:, j : j + 512])[:, :, :2].sum(-1)
        canon = np.diff(q[:, TURN[:, None] + np.arange(-1, 2), 3], axis=-1)
        assert np.array_equal(
            event(returns[:, PHASE[j, :, None] + np.arange(2)]), event(canon)
        )


def test_synthetic_opposing_answers():
    x, pos, y = synthetic()
    x = x[:6]
    pos = pos[:6]
    windows = pair_inputs(x)
    r = windows[:, :, :2].sum(-1).reshape(-1, len(OBS), 512)
    obs = np.take_along_axis(r, pair_ix(pos) + np.arange(2), axis=2).reshape(6, 2, 5, 2)
    assert matched(obs, y[:6])["all_ten"] == 6
    assert matched(obs[:, ::-1], y[:6])["all_ten"] == 0
    np.testing.assert_allclose(x[:, 0].sum(1), x[:, 1].sum(1))


def test_shape_and_scales():
    v = torch.randn(9, 512, dtype=torch.float64)
    s = torch.cat(bands(v), dim=1)
    torch.testing.assert_close(v.square().sum(1), s.square().sum(1))
    x = np.zeros((4, 512))
    x[:, 79] = 1
    assert contrast(x).shape == (4, 81)
    assert np.array_equal(contrast(x)[:, 33], np.ones(4))


def test_embedding_projection_and_sliding():
    torch.manual_seed(91)
    model = Tasks(d=16, heads=2)
    basis = torch.linalg.qr(torch.randn(16, 16)).Q[:, :6]
    x = relative(quotes(3))
    codes = encode(model, basis, x, stream=True)
    assert codes.shape == (3, 65, 6)
    for j in (0, 1, 15, 31, 32, 47, 64):
        row = x[:, j : j + 512].copy()
        row[:, 0, 0] = 0
        np.testing.assert_allclose(
            codes[:, j], encode(model, basis, row), atol=2e-5, rtol=2e-5
        )
    row = torch.FloatTensor(x[:, :512])
    h = model.encoder(row).detach().requires_grad_(True)
    out = project(h, basis) @ basis.T
    g = torch.randn_like(out)
    expected = g @ basis @ basis.T * (16 / 6) ** 0.5
    torch.testing.assert_close(torch.autograd.grad(out, h, g)[0], expected)


def test_probe_and_charge(monkeypatch):
    monkeypatch.setitem(CFG, "compact", 6)
    torch.manual_seed(0)
    net = Tasks(d=16, heads=2)
    basis = torch.linalg.qr(torch.randn(16, 16)).Q
    x = relative(quotes(18)[:, :512])
    s = calibrated(net, basis, x, True)
    z = encode(net, basis, x)
    for k in ("live", "pca"):
        spec = s[k]
        data = z if k == "live" else thin(z, spec["basis"])
        assert data.nbytes == 18 * (16 if k == "live" else 6) * 4
        for label in ("direct", "ridge"):
            w, b = spec[label]
            value = data @ w + b
            if label == "direct":
                h = (
                    data
                    if k == "live"
                    else data @ spec["basis"][1].T + spec["basis"][0]
                )
                actual = (
                    net.decode(torch.tensor(h, dtype=torch.float32) @ basis.T)
                    .detach()
                    .numpy()
                )
                np.testing.assert_allclose(
                    value, actual.reshape(18, -1), atol=3e-5, rtol=3e-5
                )
                value = value[:, ::4]
            idx = PHASE[:3]
            sampled = uv(data.reshape(6, 3, -1), spec, label, idx)
            for i in range(3):
                np.testing.assert_allclose(
                    sampled[:, i],
                    value[i::3][:, idx[i, :, None] + np.arange(2)],
                    atol=1e-9,
                )
    y = np.concatenate(
        (x[:, :, :2].sum(-1, keepdims=True), x[:, :, :1], x[:, :, 2:]), 2
    ).reshape(18, -1)
    diff = price_error(np.eye(18), {"direct": (y, np.zeros(2048))}, x, np.ones(18))
    np.testing.assert_allclose(diff, 0, atol=1e-10)


def test_scoring_counts_and_wrong_history():
    days = np.arange(4)
    rows = np.zeros((4, 4), int)
    rows[:, 3] = days
    p = dict(turn=rows, swap=np.array([1, 0, 3, 2]))
    y = np.array([[1, 0], [-1, 0], [1, 0], [-1, 0]])
    a = np.repeat(y[:, None], 3, axis=1)
    values = np.stack((a, -a), axis=-1)
    result = repeated(values, y, p, days)
    assert result["score"] == 1 and result["wrong"]["score"] == 0
    values[:, 1] = 0
    assert repeated(values, y, p, days)["score"] == 0
    values[:, 0, 1] = [1, -1]
    assert repeated(values, y, p, days)["false_alarm"] == 4


def test_scores_do_not_count_duplicated_addresses_as_dates():
    y = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    ok = np.array([[1, 1], [0, 0], [0, 0], [0, 1]])
    rows = np.zeros((4, 4), int)
    rows[:, 3] = np.arange(4)

    def score(n):
        return balanced(np.tile(y, n), np.tile(ok, n), rows, np.arange(4), ["p"], [0])

    a = score(1)
    b = score(13)
    np.testing.assert_allclose(a["influence"], b["influence"])
    assert a["score"] == b["score"]
    table = intervals(
        {"normal": (0.03, a["influence"]), "none": (0.0, np.zeros(4))}, np.arange(4)
    )
    assert not table["simultaneous"]["none"]["informative"]
    assert table["simultaneous"]["normal"]["lo"] < 0.03


def test_cycles(monkeypatch):
    monkeypatch.setitem(CFG, "epochs", 3)
    monkeypatch.setitem(CFG, "per_epoch", 2)
    rows = np.array([[i, i + 200, 0, i // 2] for i in range(16)])
    idx, role, mask = exposure(rows, 42, 6, 8)
    assert mask.shape == (6, 8, 64)
    for block in idx.reshape(3, -1):
        np.testing.assert_array_equal(np.sort(block), np.arange(16))
    for i in range(16):
        assert (np.diff(role[idx == i].astype(int)) != 0).all()
    assert all(len(set(rows[q, 3])) == 8 for q in idx)


def test_storage_claim_needs_both_seeds_and_control(monkeypatch):
    from src.statistics import decide
    from copy import deepcopy

    monkeypatch.setitem(CFG, "resamples", 1000)
    monkeypatch.setitem(CFG, "width", 512)
    monkeypatch.setitem(CFG, "compact", 48)

    def result(v):
        return dict(score=v, influence=(np.tile([1.0, -1.0], 12) * 0.001 * v).tolist())

    def arm(v):
        return {
            k: dict(**result(v), wrong=result(0.1))
            for k in ("turn", "pair", "far", "profile", "opposed")
        }

    rows = np.zeros((24, 4), int)
    rows[:, 3] = np.arange(24)
    p = {name: rows for name in ("single", "opposite", "turn", "pairs")}
    data = {
        str(seed): {
            a + "_" + m: arm(x)
            for m in ("direct", "ridge")
            for a, x in zip(
                ("zeroA", "zeroB", "A", "B", "C"),
                (0.4, 0.4, 0.57, 0.66, 0.59),
                strict=True,
            )
        }
        for seed in CFG["seeds"]
    }
    fixed = {name: arm(0.60) for name in ("mix48", "mix512", "close48", "close512")}
    good = decide(data, fixed, p)
    assert good["numerical_only"]["combined"]
    assert all(good["numerical_only"]["passed"].values())
    assert good["scope"] == "mechanism_only" and not good["promotion_allowed"]
    assert good["protection"] == "unresolved_original_coverage"
    simpler = deepcopy(fixed)
    simpler["mix512"] = arm(0.70)
    alt = decide(data, simpler, p)
    assert (
        not alt["numerical_only"]["combined"]
        and alt["numerical_only"]["relative_evidence"]["far"]
    )
    assert not alt["promotion_allowed"]
    data["43"]["B_ridge"] = arm(0.3)
    assert not decide(data, fixed, p)["numerical_only"]["combined"]


def test_calendar_mass_equals_original_scorer(monkeypatch):
    from src.questions import balanced_coverage

    monkeypatch.setitem(CFG, "min_products", 2)
    monkeypatch.setitem(CFG, "min_blocks", 2)
    monkeypatch.setitem(CFG, "min_effective", 2)
    rows = np.array(
        [[0, 0, 0, 10], [0, 0, 0, 11], [0, 0, 1, 12], [0, 0, 1, 13], [0, 0, 2, 14]]
    )
    y = np.array(
        [[1, 1, 1, 1], [1, -1, 0, 0], [1, -1, 0, 0], [-1, 0, 0, 0], [1, 1, 0, 0]]
    )
    cover = balanced_coverage(rows, y)
    assert cover["balanced_products"] == 2 and cover["scored_questions"] == 9
    assert cover["blocks"] == 4 and cover["raw_blocks"] == 5
    days = np.unique(rows[:, 3])
    for day in days:
        ok = np.broadcast_to((rows[:, 3] == day)[:, None], y.shape)
        item = balanced(y, ok, rows, days, ["x", "y", "z"], [0])
        assert item["score"] == pytest.approx(cover["block_weights"][str(day)])
    other = balanced_coverage(rows, np.tile(y, 7))
    assert cover["effective"] == pytest.approx(other["effective"])


def test_no_best_of_two_calendar_gates(monkeypatch):
    from src.questions import balanced_coverage

    for k, v in dict(min_products=2, min_blocks=2, min_effective=4).items():
        monkeypatch.setitem(CFG, k, v)
    y = np.zeros((8, 20), int)
    y[:4, :2] = [1, -1]
    y[4:] = np.tile([1, -1], 10)
    rows = np.zeros((8, 4), int)
    rows[4:, 2] = 1
    rows[:, 3] = [0, 0, 0, 0, 1, 2, 3, 4]
    why = balanced_coverage(rows, y)
    assert why["effective"] == pytest.approx(3.2)
    assert why["raw_eligible"] and not why["eligible"]
    rows[:, 3] = [1, 2, 3, 4, 0, 0, 0, 0]
    why = balanced_coverage(rows, y)
    assert not why["raw_eligible"] and not why["eligible"]
    rows[:, 3] = [1, 2, 3, 4, 0, 0, 5, 5]
    why = balanced_coverage(rows, y)
    assert not why["raw_eligible"] and why["eligible"]
