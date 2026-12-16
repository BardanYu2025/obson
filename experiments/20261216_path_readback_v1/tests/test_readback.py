import numpy as np
import torch
from src.candles import batch, inputs
from src.model import Codec
from src.path import (
    apply,
    fit,
    spectrum,
    turns,
    describe,
    drift,
    ridge,
    measure,
    summary,
)
from src.screen import panel, across


def synthetic(n=32):
    g = np.random.default_rng(19)
    z = g.normal(size=(40, n, 4))
    p = g.normal(size=(40, n))
    y = (g.normal(size=(40, n)) + 0.5 * z[:, :, 0]).cumsum(1)
    return z, p, y


def test_diagonalization():
    for n in [17, 512]:
        e = synthetic(n)[1]
        q = spectrum(e)
        lam = 4 * np.sin(np.pi * np.arange(n) / (2 * n)) ** 2
        np.testing.assert_allclose((e**2).sum(1), (q**2).sum(1))
        np.testing.assert_allclose(
            (np.diff(e, axis=1) ** 2).sum(1), (lam * q**2).sum(1)
        )


def test_pareto():
    z, p, y = synthetic()
    m = fit(z, p, y)
    x = apply(m, z, p)
    for k in x:
        np.testing.assert_allclose(x[k].mean(1), p.mean(1), atol=1e-11)
    for d in [0, 1]:
        errs = {k: (np.diff(v - y, n=d, axis=1) ** 2).sum() for k, v in x.items()}
        assert (
            errs["ordered"]
            <= min(errs[a] for a in ["scalar", "original", "local"]) + 1e-8
        )
    np.testing.assert_allclose(
        np.diff(x["local"], axis=1), np.diff(z, axis=1) @ m["w"], atol=1e-10
    )
    np.testing.assert_allclose(apply(m, z[:2], p[:2])["ordered"], x["ordered"][:2])


def test_degenerate():
    a = np.ones((6, 64))
    z = np.zeros((6, 64, 4))
    m = fit(z, a, a * 2)
    assert np.isfinite(m["ordered"]).all()
    assert np.array_equal(apply(m, z, a)["ordered"], a)


def test_counterexample():
    for rate in [-1.0, 3.0]:
        price = rate * np.arange(513)
        now = price[1:] - price[1]
        old = price[:-1] - price[0]
        np.testing.assert_array_equal(now - old, 0.0)
        np.testing.assert_array_equal(np.diff(now), rate)
        np.testing.assert_array_equal(
            drift(now[None, :], old[None, :], np.array([rate])), 0.0
        )


def test_shape_and_turns():
    x = np.array([[0.0, 2.0, 0.0, 1.0, 0.0], [2.0, 0.0, 0.5, 0.0, 1.0]])
    np.testing.assert_array_equal(turns(x), [[1, -1, 1], [0, 0, 0]])
    a = describe(x)
    np.testing.assert_array_equal(a, [[-1, 1, 1], [1, 1, 1]])
    assert summary(a, a)["first"] == 1


def test_true_path():
    b = batch(torch.Generator().manual_seed(13), 0)
    x = b["now"].double().numpy()
    y = x[:, :, 3]
    s, _ = measure(
        y, b["old"][:, :, 3].numpy(), dict(now=x, p=x, anchor=b["offset"].numpy()), y
    )
    assert s["hits"] == s["truth"] and s["precision"] == s["recall"] == 1
    assert s["gap_mae"] == s["close_mae"] == 0
    assert s["overlap"] < 1e-5 and s["lost"] == 0


def test_dual_solve():
    z, p, y = synthetic()
    x = np.column_stack([p, z[:, :, 0]])
    w = ridge(x, y[:, 0])
    scale = x.std(0, ddof=1)
    a = x / scale
    np.testing.assert_allclose(
        w, np.linalg.solve(a.T @ a + 0.4 * np.eye(64), a.T @ y[:, 0]) / scale
    )


def test_small_pipeline():
    torch.set_num_threads(1)
    with torch.inference_mode():
        m = Codec()
        s = dict(level=25.0, delta=1.0)
        a = panel(m, s, 11, 0, 32)
        b = panel(m, s, 15, 32, 32)
        q = fit(a["z"], a["p"][:, :, 3], a["now"][:, :, 3])
        out = across(m, s, a, b, q["w"])
        assert out["zero"]["skill"] == 0.0
        assert np.isfinite(out["full_plus_anchor"]["mae"])
        assert inputs(torch.zeros(1, 512, 4)).shape == (1, 512, 5)
