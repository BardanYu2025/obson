import torch

from src.moments import views, normalize, kernels, objective, gain, Reader
from src.scenes import panel, stream
from src.write import store, observe, quote
from src.study import compare, jump, models


def test_grams_and_direct_regression_agree():
    g = stream(3)
    y = torch.randn(9, 13, dtype=torch.float64, generator=g)
    h = torch.randn(9, dtype=torch.float64, generator=g)
    q = normalize(y)
    t = q[:, :, None] * q[:, None, :]
    T = t[:, ~torch.eye(13, dtype=bool)]
    single, full = kernels(y)
    first = torch.cat([q, q * q], 1)
    for K, F in [(single, first), (full, T)]:
        torch.testing.assert_close(K, F @ F.T / F.size(1), atol=1e-12, rtol=1e-12)
        X = h - h.mean()
        Y = F - F.mean(0)
        slope = X @ Y / (X @ X + 9 * 1e-4)
        gain2 = (
            Y.square().mean()
            - (Y - X[:, None] * slope).square().mean()
            - 1e-4 * slope.square().mean()
        )
        torch.testing.assert_close(gain(h, K), gain2, atol=1e-12, rtol=1e-12)


def test_difference_only_in_cross_gradient():
    x, _ = panel(stream(82), 3)
    m = Reader()
    c = views(x)
    a = m(c)
    first, h = objective(a, c, False)
    both, b = objective(a, c, True)
    assert torch.equal(first, both) and torch.equal(h, b)
    d = torch.autograd.grad(both - first, a, retain_graph=True)[0]
    pure = -sum(gain(a[:, j], kernels(c[:, 1 - j])[1]) for j in [0, 1]) / 2
    assert d.norm() > 0
    torch.testing.assert_close(d, torch.autograd.grad(pure, a)[0])


def dummy():
    d = torch.randn(9, 4, generator=stream(3))
    return dict(
        d=d,
        first=torch.zeros(6, 3),
        basis=torch.linalg.qr(d[:8].double(), mode="complete").Q,
    )


def test_storage_and_null_projection():
    z = torch.randn(10, 4096, generator=stream(11))
    z[:, :3] = torch.tensor([512.0, 100.0, 1.0])
    w = dummy()
    vals = torch.randn(10, 2, generator=stream(12))
    a, b = observe(store(z, w, vals), w)
    c, d = observe(store(z, w, -vals), w)
    assert torch.equal(a, vals) and torch.equal(c, -vals) and torch.equal(b, d)
    torch.testing.assert_close(quote(b, w), quote(z, w), atol=3e-6, rtol=1e-6)


def test_exact_quartets_and_isolated_observation():
    for shift in [True, False]:
        x, y = panel(stream(42), 8, shift)
        v = x.reshape(8, 4, 4, 128, 4)
        assert (v[:, :, ::2].diff(dim=1) == 0).all()
        assert torch.equal(x[:, 1:, 0], x[:, :-1, 3])
        assert (y[:, 1].view(8, 4) == torch.tensor([1, -1, -1, 1])).all()
        assert (y[:, 0].view(8, 4).diff(dim=1) == 0).all()
        f = Reader()(views(x))
        assert (f[:, 0].view(8, 4).diff(dim=1) == 0).all()


def test_score_prior_cannot_pass():
    x, y = panel(stream(6), 8)
    marks = {
        k: y
        for k in [
            "joint",
            "single",
            "initial",
            "simple",
            "direct",
            "moment",
            "moment_direct",
        ]
    }
    marks["prior"] = y[:, :1].expand(-1, 2)
    coefs = {k: torch.tensor([0.0, 1.0]) for k in ["joint", "single", "initial"]}
    stats = compare(x, y, x, marks, 0.0, coefs, False)
    assert stats["methods"]["joint"]["complete"] == 8
    assert stats["methods"]["prior"]["complete"] == 0
    assert stats["methods"]["prior"]["surprise"] == 0.0


def test_jump_scoring(monkeypatch):
    from src import study

    def embed(m, w, ms, x):
        return {"joint": Reader()(views(x))}, x.clone(), 0.0, None, None

    monkeypatch.setattr(study, "write_check", embed)
    s = jump(None, None, models(873))
    assert s["mean_delta"] == [0.0, -8.0, -1.0, 1.0, 8.0]
    assert s["responded"] == 1 and s["flat_false"] == 0


def test_complete_masked_read_on_artificial_prices():
    from src.study import write_check, fit_reader
    from src.identity import CFG
    from src.net import State

    m = State("J")
    x, y = panel(stream(24), 2, True)
    marks, out, d, _, _ = write_check(m, dummy(), models(873), x)
    assert sorted(marks) == sorted(CFG["methods"])
    probes = {k: fit_reader(marks[k], y) for k in ("initial", "single", "joint")}
    evidence = compare(x, y, out, marks, d, probes, True)
    assert evidence["methods"]["prior"]["complete"] == 0
