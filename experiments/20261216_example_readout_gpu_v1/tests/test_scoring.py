import numpy as np
import torch
import pytest
from src import metrics, episodes, encoding, order
from src.identity import SOURCE, CFG
from src.panel import canonical, question
from src.net import Reader
from src.evaluate import encode, swaps
from src.data import DT
from src.calendar import trading_calendar


def test_market_boundary():
    t = np.array([1 * 1440 + 900, 1 * 1440 + 1260, 2 * 1440 + 60, 4 * 1440 + 570])
    d, contract = trading_calendar(t, np.array([1, 4]), np.array([5, 6]))
    assert d.tolist() == [1, 4, 4, 4] and contract.tolist() == [5, 6, 6, 6]
    d = episodes.questions(np.zeros((1, 64, 4), dtype="i8"))
    assert d.tolist() == [[0, -1, -1]]


def test_ties_and_signs():
    x = np.full((4, 512, 4), 100)
    x[:, :47, 1] = 102
    x[:, 47, 1] = 102
    x[1:, 48, 1] = 103
    x[2, 48, 3] = 103
    x[3, 51] = 104
    y = np.array([[0, 59, 59], [1, 1, 59], [2, 1, 1], [3, 1, 4]])
    assert np.array_equal(question(x, np.zeros(4, int), 1, 47, 59), y)
    assert np.array_equal(
        question(-x[:, :, [0, 2, 1, 3]], np.zeros(4, int), -1, 47, 59), y
    )
    a = encoding.store(x)
    q = encoding.values(a)
    assert np.array_equal(
        question(q[:, :, [0, 1, 2, 0]], np.zeros(4, int), 1, 47, 59), y
    )
    assert canonical(x).shape == x.shape


def test_match_and_denominator():
    rng = np.random.default_rng(1733)
    rows = 27 * 4 * 4
    block = np.repeat(np.arange(27), 16)
    names = np.tile(np.repeat(["a", "b", "c", "d"], 4), 27)
    y = np.tile([1, -1, 0, 0], rows // 4)
    a = dict(product=names, block=block, rank1=y)
    draw, st = metrics.examples(a, a, "rank1")
    assert st.shape == (2, 32, 2, 16)
    for bank, test, d in draw:
        assert not set(names[bank]) & set(names[test])
        assert np.all(y[bank[d[:, 0]]] == 1) and np.all(y[bank[d[:, 1]]] == -1)
    x = np.stack([y, -y], axis=1)
    m, _ = metrics.retrieve(a, a, "rank1", x, x, draw)
    assert m["auc"] == 1 and m["cells"] == 108 and m["p10"] == 1
    f = dict(whole=x, address=x, time=x, activity=x, shifted=rng.normal(size=x.shape))
    a.update({"rank-1": y, "repeated": y})
    s, detail = metrics.rank_all(a, a, f, f)
    assert s["1"]["whole_cosine"]["auc"] == 1 and detail["rank1_address"].shape == (
        rows,
        32,
    )
    assert metrics.paired(m, m)["ci95"] == [0.0, 0.0]
    c = metrics.paired(m, s["1"]["shifted"])
    assert c["ci95"][0] > 0


def test_directions_and_both_seeds_required():
    def rec(ok):
        return dict(
            verdict=dict(
                sides={
                    k: dict(signal=ok, value=True, location=True, whole_signal=ok)
                    for k in ("1", "-1")
                },
                retention={"order": True},
                exact_order=False,
            )
        )

    with pytest.raises(ValueError):
        metrics.decide({42: rec(True)})
    trials = {42: rec(True), 43: rec(True)}
    assert metrics.decide(trials)["beats_fixed"]
    trials[43]["verdict"]["sides"]["-1"]["value"] = False
    assert metrics.decide(trials)["scope"] == "signal_only_keep_simple"
    trials[42]["verdict"]["sides"]["1"]["signal"] = False
    assert metrics.decide(trials)["scope"] == "stop_example_objective"
    assert len(SOURCE["strong"]["1"]["fixed"]) == 21 and CFG["updates"] == 4096


def test_calibration():
    n = 60
    rng = np.random.default_rng(16)
    y = rng.normal(size=(n, 3))
    old = rng.normal(size=(n, 256))
    previous = rng.normal(size=(n, 256))
    bank = {"whole": old, "previous": previous}
    f = {"old": y, "delta": np.tile([-1, 0, 1], 20)}
    w = metrics.readers(f, bank)
    pred = metrics.read_old(w, f, bank)
    assert np.array(pred["confusion"]).sum() == n
    pairs = np.arange(20).reshape(10, 2, 1)
    labels = -np.ones(10)
    assert order.predict(pairs, order.fit(pairs, labels)).shape == (10, 2)


def test_disk_only_and_swap(tmp_path):
    rng = np.random.default_rng(127)
    bars = np.zeros(1023 * 12, dtype=DT)
    q = 10000 + rng.integers(-2, 3, len(bars)).cumsum()
    bars["x"][:, :4] = np.stack([q, q + 2, q - 2, q], 1)
    seq = dict(offset=np.arange(12) * 1023, starts=np.arange(12))
    path = tmp_path / "rows.npz"
    dev = torch.device("cpu")
    m = Reader()
    _, prices = encode(m, dev, seq, bars, path, True)
    saved = metrics.reload_bank(path)
    assert prices.shape == (12, 512, 4) and saved["address"].shape == (12, 256)
    assert saved["whole"].dtype == np.float16
    assert saved["time"].shape == (12, 128)
    with torch.no_grad():
        p = encoding.integer(bars["x"][1:513, :4][None])
        expected = m.read(torch.from_numpy(encoding.store(p)))[0]
    np.testing.assert_allclose(saved["whole"][0], expected.half().numpy()[0], atol=2e-4)
    blocks = {}
    for field in (1, 2):
        ix = np.arange(12) * 1023
        bars["x"][ix + 254, field] += np.tile([-1, 1], 6)
        for part, ix in [("calibration", ix[:6]), ("development", ix[6:])]:
            blocks[part, field] = dict(ix=ix, y=np.tile([-1, 1], 3))
    # Use valid intervened envelopes even if consecutive closes differ.
    for i in np.arange(12) * 1023:
        bars["x"][i + 255, :4] = bars["x"][i + 254, :4]
        bars["x"][i + 254, 1] += 1
        bars["x"][i + 254, 2] -= 1
    result, records = swaps(m, bars, blocks, dev)
    assert result["high"]["n"] == 6 and records["low_answers"].shape == (6, 3, 2)


def test_seed_decision_same_cells_and_whole_gate():
    side = SOURCE["strong"]["1"]
    import copy
    import json

    tests = {}
    for arm in ("control", "example"):
        search = {}
        for key in ("1", "-1"):
            r = SOURCE["strong"][key]["fixed"]["activity_feedback422"]
            address = copy.deepcopy(r)
            whole = copy.deepcopy(r)
            if arm == "example":
                address["auc"] += 0.05
                address["block_credit"] = (
                    np.array(address["block_credit"])
                    + np.array(address["count"]) * 0.05
                ).tolist()
            search[key] = dict(address=address, whole=whole)
        search["repeated"] = {"whole": {"auc": 1.0}}
        tests[arm] = dict(
            search=search,
            legacy={"1": SOURCE["old_u"]["42"]},
            local={k: {"macro": 0.8} for k in ("1", "-1")},
            swap={
                "high": {"n": 4, "six_correct": 1},
                "low": {"n": 2, "six_correct": 1},
            },
        )
    gate = metrics.seed_decision(42, tests)
    assert all(
        t["signal"] and not t["whole_signal"] and t["value"]
        for t in gate["sides"].values()
    )
    assert (
        metrics.decide({i: {"verdict": gate} for i in (42, 43)})["scope"]
        == "addressed_only"
    )
    json.dumps(gate, allow_nan=False)
    assert len(side["fixed"]) == 21
