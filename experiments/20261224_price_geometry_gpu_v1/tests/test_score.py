from types import SimpleNamespace
import torch
import numpy as np
from src.readout import Ridge, labels, summary, correct, lower_bounds, four, raw
from src.train import initialize
from src.inference import Precision
from src.evaluate import calibration, context, run_full, extreme
from src.price import monitor, interventions
from src.identity import save
from src.preflight import check_lengths


def fixture():
    rng = np.random.default_rng(342)
    candles = 101 + rng.normal(size=(16, 512))
    q = np.stack([candles, candles + 1, candles - 1, candles], -1)
    for i, window in enumerate(q):
        window[0, 0] = 101
        window[255, 3] = 99 if i % 4 < 2 else 104
        window[[12, 67][i % 2], 2] = 88
        window[[67, 12][i % 2], 1] = 112
    rows = [["p", "contract", i, i // 4, 512, 1] for i in range(len(q))]
    data = SimpleNamespace(
        full={(k, 1): rows for k in ["train", "calibration", "development"]},
        scale=np.ones((3, 6, 2)),
    )
    data.arrays = lambda r: (q[[x[2] for x in r]], np.full(len(r), 0.1))
    return q, data


def test_order():
    q, _ = fixture()
    cells, _ = labels(q)
    assert list(cells) == [0, 1, 2, 3] * 4
    easy = np.where((cells == 1) | (cells == 2), 1, -1)
    assert summary(correct(np.where(cells < 2, 1, -1), cells), cells)["equal"] == 0.5
    lower = lower_bounds(
        {"direct": easy > 0, "learned": np.ones(16, bool)}, cells, np.arange(16) // 4
    )
    assert lower["direct"] == [0.5, 0.5]
    alt = four(q, np.full(len(q), 0.2))
    assert extreme(alt)[0].tolist() == [1, -1, -1, 1] * 16
    for a, b, c, d in raw(alt).reshape(16, 4, -1):
        np.testing.assert_allclose(a - b, c - d, atol=1e-11)


def test_ridge_matches_weighted_primal():
    rng = np.random.default_rng(4531)
    x = rng.normal(size=(18, 6))
    c = np.arange(18) % 4
    w = 18 / (4 * np.bincount(c)[c])
    y = (c % 2) * 2 - 1
    probe = Ridge(x, c, True)
    design = np.column_stack([np.ones(len(x)), x])
    penalty = np.diag([0] + [0.001 * probe.scale] * 6)
    sol = np.linalg.solve(
        design.T @ (w[:, None] * design) + penalty, design.T @ (w * y)
    )
    np.testing.assert_allclose(probe.score(x)["linear"], design @ sol, atol=1e-9)


def test_diagnostics(tmp_path):
    torch.set_num_threads(1)
    q, data = fixture()
    net, _ = initialize(873, "cpu")
    pca = (np.zeros(2048), np.eye(2048, 5))
    assert check_lengths(net, data, torch.device("cpu"))["passed"]
    p = Precision()
    probes = calibration(net, net, data, pca, p)
    assert context(net, net, data, probes, p, tmp_path)["n"] == 16
    z = run_full(net, net, data, probes, pca, 1, p, tmp_path)
    assert z["n"] == 16 and z["order"]["direction_only"]["equal"] == 0.5
    assert (
        interventions(net, q[:2, :16], np.ones(2), p)["model", "lower"]["min_count"]
        == 2
    )
    save(tmp_path / "scores.json", z)
    save(tmp_path / "monitor.json", monitor(net, data, "calibration", tmp_path, 0))


def test_old_views_and_public(tmp_path, monkeypatch):
    from src.public import Public, public_weights
    from src.price import core, cold
    from src.identity import CFG

    q, d = fixture()
    net, _ = initialize(873, "cpu")
    pub = Public()
    pub.load_state_dict(public_weights(net))
    assert not any("head." in k or "fixed." in k for k in pub.state_dict())
    q = q[:4].copy()
    q[:, :, 1] = q.max(2)
    q[:, :, 2] = q.min(2)
    v = pub.save_window(q[0])
    p = pub.recover(v)
    assert p.shape == (512, 4) and v.numel() == 4096 and p[0, 0] == q[0, 0, 0]
    d.core = d.full["development", 1][:4]
    d.support = {
        "full": dict(effective=1, products=1),
        "tick": dict(effective=1, products=1),
    }
    d.tape = np.column_stack([np.arange(512), np.rint(q[0] * 1e4)]).astype("i8")
    d.short = {
        ("development", 1): [["p", "c", 0, 1, n, 1] for n in [1, 6, 54, 130, 334]]
    }
    obs = Precision()
    monkeypatch.setitem(CFG, "lengths", [16])
    out = core(net, net, d, obs, tmp_path)
    assert not out["decisions"]["model"]["all_views_and_wick"]
    save(tmp_path / "old.json", out)
    assert len(cold(net, d, 1, obs)) == 5


def test_protection_can_veto_gains():
    from src.evaluate import decision

    old = dict(lost=[], decisions=dict(model=dict(all_views_and_wick=True)))
    full = dict(
        price=dict(joint=0.8, far=0.6),
        base=dict(joint=0.8, far=0.6),
        lower_bounds={
            name: [0.03, 0.1]
            for name in ("direct", "fixed", "initial", "raw", "tail", "linearized")
        },
    )

    def ok():
        return decision(old, full, dict(passed=True), dict(passed=True))["all_pass"]

    assert ok()
    old["lost"].append("prefix-64/lower")
    assert not ok()
    old["lost"].clear()
    full["lower_bounds"]["direct"] = [0.02, 0.07]
    assert not ok()
    z = Precision()
    x = torch.ones(2, 4094)
    z.record(x, x, torch.zeros(2, 1, 4), torch.full((2, 1, 4), 0.0015))
    assert not z.result()["passed"]
