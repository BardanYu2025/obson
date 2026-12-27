"""Synthetic histories only. Protect the chronological boundary and attribution."""

import numpy as np
import pytest
from types import SimpleNamespace
from src import forecast as f, horizon as h, skill
from src.tape import BLOCK


def panel():
    # The first label cannot jump into an adjacent contract even if the minute follows.
    tape = np.full((3 * 550, 5), 100, dtype=np.int64)
    tape[:, 0] = np.arange(len(tape)) + BLOCK
    rows = [("x", "c", i * 550, i) for i in range(3)]
    tape[550 + 515 :, 0] += 5
    for j in (0, 550, 1100):
        tape[j + 512 : j + 528, 4] += np.arange(1, 17)
    tape[1100 + 512, 4] = 100
    c = h.address_clock(tape, rows, {0: 512, 550: 550 + 530, 1100: len(tape)})
    return SimpleNamespace(
        tape=tape, future={"development": c}, rows={"development": rows}
    )


def test_end_gap_tie_and_path():
    p = panel()
    truth = h.targets(p, "development")
    assert np.isnan(truth[1][0]).all()
    assert truth[1][1, 2] == 1
    assert np.isnan(truth[5][1]).all()
    assert truth[1][2, 1] == 1
    np.testing.assert_allclose(truth[5][2, 3], 1e4 * np.log(1.05))
    path = np.r_[100, 100, 102 + np.arange(14)]
    np.testing.assert_allclose(
        truth[15][2, 4], np.linalg.norm(np.diff(np.log(path))) * 1e4
    )
    p.tape[1100 + 512, 0] += 1
    with pytest.raises(ValueError, match="clock"):
        h.targets(p, "development")


def test_seal_future_and_purge():
    p = panel()
    p.future["fit"] = p.future["development"].copy()
    with pytest.raises(ValueError, match="touch"):
        h.qualify(p)
    # A late window in the previous block overlaps the first held history.
    t = np.array([100, BLOCK - 20, BLOCK + 10])
    clock = np.column_stack((t - 50, t))
    train, val = h.purged(clock)
    assert train.tolist() == [True, False, False] and val.tolist() == [
        False,
        False,
        True,
    ]


def synthetic(n, seed=109):
    rng = np.random.default_rng(seed)
    prices = 100 + rng.normal(size=(n, 512, 4))
    prices.sort(axis=2)
    q = prices[:, :, [1, 3, 0, 2]]
    z = rng.normal(size=(n, 4093)).astype("f4")
    fresh = rng.normal(size=z.shape).astype("f4")
    y = np.column_stack(
        (np.eye(3)[np.arange(n) % 3], rng.normal(size=n), rng.random(n))
    )
    return f.observed(q, z, fresh), y


def test_query_independence_and_no_price_shortcut():
    tr, y = synthetic(45)
    test, _ = synthetic(6, 55)
    out, weights, report = f.forecasts(tr, test, y, 1)
    # Replace all non-embedding inputs, including the scale. Change other query embeddings.
    other, _ = synthetic(6, 661)
    other["content"][0] = test["content"][0]
    alt, w, _ = f.forecasts(tr, other, y, 1)
    for method in f.METHODS:
        key = method + "_content"
        np.testing.assert_allclose(alt[key][0], out[key][0], atol=1e-9)
    for name in weights:
        np.testing.assert_array_equal(weights[name], w[name])
        assert report[name]["bounded_df"] <= np.sqrt(len(y)) + 1e-7
    assert out["ridge_content"].shape == (6, 5)
    np.testing.assert_array_equal(out["naive"][:, 3], 0)


def test_strictly_earlier_training_only():
    tr, y = synthetic(50)
    use = np.arange(len(y)) < 38
    te, _ = synthetic(8, 55)
    a, w, _ = f.forecasts(tr, te, y, 5, use)
    y[~use] *= 13
    for x in tr.values():
        x[~use] = 450
    b, v, _ = f.forecasts(tr, te, y, 5, use)
    for k in w:
        np.testing.assert_array_equal(v[k], w[k])
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_no_future_price_in_input_or_query_selection():
    p = panel()
    tr, y = synthetic(35)

    def predict():
        q = np.stack([p.tape[i : i + 512, 1:] for _, _, i, _ in p.rows["development"]])
        z = np.ones((len(q), 4093), dtype="f4")
        return f.forecasts(tr, f.observed(q, z, z), y, 1)[0]

    a = predict()
    before = h.targets(p, "development")[1][2, 3]
    p.tape[1100 + 512 :, 4] += 999
    assert before != h.targets(p, "development")[1][2, 3]
    b = predict()
    for k in a:
        assert len(a[k]) == 3
        np.testing.assert_array_equal(a[k], b[k])


def test_brier_ties_and_intervals():
    sim = np.array([[0.7, 0.5, 0.5, 0.5, -0.1]])
    score = f.votes(sim, np.arange(5)[:, None], 2)
    assert score.item() == pytest.approx(1)
    np.testing.assert_allclose(
        f.simplex(np.array([[2.0, 0.1, -1.0], [0, 0, 0]])), [[1, 0, 0], [1 / 3] * 3]
    )
    y = np.array([[1.0, 0.0, 0.0, 4.0, 2.0]])
    pred = np.array([[0.0, 1.0, 0.0, 7.0, 6.0]])
    np.testing.assert_array_equal(f.errors(y, pred), [[2.0, 3.0, 4.0]])
    assert skill.calibration(y, pred)["probability_bins"][1][-1] == [1, 1.0, 0.0]


def test_no_horizon_or_seed_rescue(monkeypatch):
    monkeypatch.setitem(h.SPEC, "draws", 120)
    cases = {k: np.ones(60) for k in (*f.ROUTES, "constant", "naive")}
    cases["ridge_content"] *= 0.8
    cases["ridge_content_scale"] *= 0.6
    b = np.arange(60) % 20
    assert (
        skill.compare("close_5", cases, b)["checks"]["ridge_content"]["status"]
        == "descriptive"
    )
    assert (
        skill.compare("close_1", cases, b * 0)["checks"]["ridge_content"]["status"]
        == "unqualified"
    )

    def result():
        return dict(
            truth={},
            controls={},
            questions={key: skill.compare(key, cases, b) for key in h.SPEC["primary"]},
        )

    arms = {k: result() for k in ["873-A", "874-A", "873-B"]}
    assert skill.consensus(arms)["close_1"]["ridge_content"] == "incremental"
    arms["874-A"]["questions"]["close_1"]["checks"]["ridge_content"]["status"] = (
        "not_established"
    )
    assert skill.consensus(arms)["close_1"]["ridge_content"] == "not_established"
    arms["873-B"]["truth"]["1"] = "bad"
    with pytest.raises(ValueError):
        skill.consensus(arms)


def test_known_signal_and_spurious_scale_are_separable():
    y = np.repeat(np.eye(3), 40, axis=0)
    outcomes = np.column_stack((y, 2 * y[:, 2] - 2 * y[:, 0], 1 + y[:, 0]))
    perm = np.arange(len(y))[::-1]
    # Exact known signal retained across disjoint queries. The shuffled labels reverse it.
    scale = np.zeros((len(y), 1))
    fit = f.paired_model(y, scale, "content", outcomes, perm)
    test = np.eye(3)
    scores = f.apply_model(test, np.zeros((3, 1)), "content", fit, 32)
    for family in f.METHODS:
        live = scores[family + "_content"]
        wrong = scores[family + "_shuffle"]
        np.testing.assert_array_equal(live[:, :3].argmax(1), np.arange(3))
        assert live[0, 3] < 0 and wrong[0, 3] > 0
        assert live[0, 4] > live[1, 4]
    # A constant content vector can only predict the average. Scale alone can discriminate.
    z = np.zeros_like(y)
    scale = (y[:, 2] - y[:, 0])[:, None]
    for key in ["content", "scale", "content_scale"]:
        x = z if key != "scale" else scale
        fit = f.paired_model(x, scale, key, outcomes, perm)
        query = f.apply_model(x[::40], scale[::40], key, fit, 32)
        for family in f.METHODS:
            returns = query[family + "_" + key][:, 3]
            if key == "content":
                np.testing.assert_allclose(returns, 0, atol=1e-10)
            else:
                assert returns[0] < 0 < returns[-1]
