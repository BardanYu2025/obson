"""Synthetic fixtures only. No external model/data execution."""

import numpy as np
import pytest
import torch
from src.data import DT, as_inputs, paired, select, swap, timeline, windows
from src.diagnose import evaluate, smoke
from src.net import Memory
from src.parents import assert_frozen, fingerprint
from src.representations import collect, fit_basis, slots
from src.score import compare, fit, interpret, predict, primary


def fixture(n=32):
    rng = np.random.default_rng(4711)
    bars = np.zeros(n * 1023, dtype=DT)
    bars["m"] = np.arange(len(bars))
    opens = 100 + rng.random(len(bars))
    close = 100 + rng.random(len(bars))
    bars["x"][:, :4] = np.round(
        np.stack(
            (opens, 102 + rng.random(len(bars)), 98 - rng.random(len(bars)), close), 1
        ),
        4,
    )
    parents = [("aa", i // 4, i * 1023, i % 4) for i in range(n)]
    panes = {}
    for part, group in [
        ("train", parents[:12]),
        ("calibration", parents[12:22]),
        ("development", parents[22:]),
    ]:
        if part == "train":
            panes[part] = dict(
                ix=np.array([p[2] for p in group]),
                phase=np.array([p[3] for p in group]),
            )
        else:
            panes[part] = {
                k: select(bars, group, i)[0] for k, i in [("high", 1), ("low", 2)]
            }
    return bars, panes


def test_independent_windows():
    bars, s = fixture()
    q = bars["x"][s["train"]["ix"][:, None] + np.arange(513), :4]
    px, local, _ = as_inputs(q)
    for j in range(2):
        a, b = windows(q[:, j : 512 + j])
        sl = slice(j * len(q), (j + 1) * len(q))
        np.testing.assert_array_equal(px[sl], a)
        np.testing.assert_array_equal(local[sl], b)
        assert not b[:, 0, 0].any()


def test_causal_addresses():
    bars, s = fixture()
    ids = s["train"]["ix"]
    for f in [1, 2]:
        for end, t in [(512, 254), (513, 253), (639, 127), (1023, None)]:
            q = paired(bars, ids, end, f)
            changed = np.argwhere((q[:, 0] != q[:, 1]).any(0))
            assert changed.tolist() == ([[t, f], [t + 1, f]] if t is not None else [])
        old = paired(bars, ids[:1], 639, f)
        other = bars.copy()
        other["x"][:127] *= 2
        other["x"][639:] *= 3
        np.testing.assert_array_equal(old, paired(other, ids[:1], 639, f))
    bad = np.array([[[100, 104, 96, 102], [112, 115, 111, 114]]])
    for f in [1, 2]:
        assert not swap(bad, f)[1].any()
    with pytest.raises(ValueError):
        timeline([], bars, 1, "final")
    with pytest.raises(ValueError):
        timeline([("IF", "IF001", 1, "train", 0, 1023)], bars, 1, "train")


def test_packing():
    for p in range(4):
        arr = slots(p)
        assert arr.shape == (128, 7)
        assert (arr[arr != 512] == np.arange(512)).all()
        assert list((arr != 512).sum(1)[[0, -1]]) == ([8 - p, p] if p else [4, 4])


def test_ridge_and_bootstrap():
    a = np.array([[[2.0, 1], [-2, 1]], [[-2, 1], [2, 1]]])
    y = np.array([1, -1])
    w = fit(a, y)
    assert w[1, 1] == 0
    assert np.array_equal(predict(a, w), np.array([[1, -1], [-1, 1]]))
    p = np.repeat(predict(a, w)[:, None, :], 3, 1)
    p[1, 1, 1] *= -1
    assert primary(p, y).tolist() == [True, False]
    s = compare(np.array([1, 1, 0]), np.array([0, 0, 1]), np.array([3, 3, 4]))
    assert s["counts"] == [2, 1] and s["delta"] == pytest.approx(1 / 3)
    assert s["ci95"] == [-1.0, 1.0]


@pytest.mark.parametrize("arm", ["current", "first"])
def test_collect_and_freeze(arm):
    torch.manual_seed(67)
    m = Memory(arm).requires_grad_(False).eval()
    key = fingerprint(m)
    bars, s = fixture()
    basis = fit_basis(m, bars, s["train"])
    assert smoke(m, bars, s["train"], basis)
    for task in ["high", "low"]:
        cohort = s["development"][task]
        f = 1 if task == "high" else 2
        data = collect(m, bars, cohort, basis, 512, f)
        assert not data["equal_X"].any()
        assert np.array_equal(data["X_offset"][:, 0], data["X_offset"][:, 1])
        assert data["PCA"][0, 0].nbytes == data["U"][0, 0].nbytes == 512
        summary, z = evaluate(m, bars, s, basis, task)
        for name in ["H_offset", "X_offset", "close", "U_other"]:
            assert summary["readers"][name]["balanced"] == 0.5
        assert summary["readers"]["raw"]["primary"] == 1
        assert z["X"].shape == (len(cohort["ix"]), 3, 2)
    assert_frozen(m, key)
    with torch.no_grad():
        next(m.parameters()).add_(1)
    with pytest.raises(RuntimeError):
        assert_frozen(m, key)


def test_rule_boundaries():
    r = dict(
        readers={
            "U": {"primary": 0.65},
            "X": {"primary": 0.8, "balanced": 0.86},
            "decoded": {"balanced": 0.99},
        },
        rounding_only={"U": 0, "H": 0},
    )
    d = {"X-U": dict(delta=0.15), "PCA-U": dict(delta=0.1, ci95=[0.01, 0.2])}
    assert interpret(r, d) == "address_write_candidate"
    d["PCA-U"]["ci95"][0] = 0
    assert interpret(r, d) == "unresolved"
    r["readers"]["U"]["primary"] = 0.85
    d["X-U"]["delta"] = 0
    assert interpret(r, d) == "query_candidate"
    r["rounding_only"]["U"] = 0.1
    assert interpret(r, d) == "precision_first"
