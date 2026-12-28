import numpy as np
import torch
import support
import toy


def test_exact_integration_and_mirror():
    rng = np.random.default_rng(8)
    for n in (1, 4, 16):
        x = rng.integers(-7, 8, size=(9, 16, n)).astype(float)
        ref = []
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            d = np.abs(a * x[:, :8, None, :, None] - b * x[:, None, 8:, None, :]).mean(
                (-1, -2)
            )
            h = np.eye(8) - np.ones((8, 8)) / 8
            ref.append(-0.5 * h @ d @ h)
        m, i = support.ratios(x)
        np.testing.assert_allclose(m, ref[0], atol=1e-12)
        np.testing.assert_allclose(
            i, (ref[0] - ref[1] - ref[2] + ref[3]) / 4, atol=1e-12
        )
        assert np.max(np.abs(i.sum(1))) < 1e-12
        np.testing.assert_allclose(support.interaction(x + 31), m, atol=1e-12)


def test_only_shared_ranges_and_rank():
    q = np.arange(16, dtype=float).reshape(1, 16, 1)
    assert abs(support.interaction(q)).max() == 0
    q[:, 8:] = q[:, :8]
    assert np.linalg.matrix_rank(support.interaction(q)[0]) == 7
    q[:, 8:] *= -1
    m, i = support.ratios(q)
    assert abs(m).max() == 0 and (i * i).sum() > 0
    assert support.residual(np.ones((1, 8, 8)))[0] < 1e-24


def test_reflected_gaps():
    x = toy.generate(24, torch.Generator().manual_seed(433))
    y = toy.four(x)
    s = (y[..., 1] - y[..., 2]).sum(-1) + (y[..., 1:, 0] - y[..., :-1, 3]).abs().sum(-1)
    torch.testing.assert_close(s, s[:, 0:1].expand_as(s), rtol=1e-6, atol=1e-6)
    assert (y[..., 1] >= y[..., 2]).all() and (y[:, :, 31, 3] == 0).all()
    t = toy.teacher(y)[:, :, 1].reshape(-1, 4, 8, 8)
    m, i = support.ratios(x.numpy().astype(np.float64).reshape(-1, 16, 16))
    np.testing.assert_allclose(m, t[:, 0], atol=5e-7)
    np.testing.assert_allclose(i, toy.mix(t), atol=5e-7)


def test_zero_projection_and_readout():
    torch.manual_seed(20)
    x = toy.four(toy.generate(12, torch.Generator().manual_seed(7)))
    assert toy.mix(x).abs().max() < 1e-7
    four = x.flatten(2) @ torch.randn(256, 9) + 1.5
    assert toy.mix(four).abs().max() < 5e-6
    net = toy.Writer()
    assert net.response(x.reshape(-1, 256), "pair").abs().max() == 0


def test_protected_price_and_gradient():
    b = torch.tensor([1.0, -2.0, -0.0, 3.0])
    u = torch.tensor([0.5, -0.5, 0.0, 0.1], dtype=torch.double, requires_grad=True)
    f = toy.gate(b, u)
    assert toy.different(toy.gate(f, u, True), b) == 0
    torch.testing.assert_close(torch.autograd.grad(f.sum(), u)[0], b.abs().double())
    assert torch.autograd.gradcheck(lambda z: toy.gate(b, z), (u,))
    res = toy.pressure()
    assert (
        res["correct_factor_mismatch"] == 0
        and min(res["float32_mismatch"], res["inverse_off_by_1e_6"]) > 0
    )


def test_original_window_gate():
    q = np.array(
        [
            [[1, 2, 1, 1], [2, 4, 0, 3], [2, 2, 1, 2]],
            [[2, 3, 1, 1], [1, 2, 0, 1], [3, 3, 1, 2]],
        ]
    )
    seq, opp = support.facts(q)
    assert not seq.any() and not opp.any()
    counts = support.support(
        np.ones(80, bool), np.arange(80) % 20, np.repeat([0, 1], 40)
    )
    assert counts["effective"] == 2.0 and not support.eligible(counts, 80, 20)


def test_temporal_covariance_and_reflections():
    x = toy.generate(40, torch.Generator().manual_seed(21))
    y = toy.four(x)
    t = toy.teacher(y)[:, :, 0]
    torch.testing.assert_close(t[:, 0], toy.mix(t), atol=1e-6, rtol=1e-6)
    ref = support.trajectory(x.numpy().astype(float).reshape(-1, 16, 16))
    np.testing.assert_allclose(t[:, 0].numpy().reshape(-1, 8, 8), ref, atol=1e-6)
    for k in (4, 8, 32):
        q = np.random.default_rng(222).normal(size=(6, 16, k, 4))
        ref = support.trajectory(q)
        u = q.mean(-1)
        d = u[:, :, :, None] - u[:, :, None, :]
        np.testing.assert_allclose(
            ref, (d[:, :8, None] * d[:, None, 8:]).mean((-2, -1)) / 2, atol=1e-12
        )
        assert (np.linalg.matrix_rank(ref) <= min(8, k - 1)).all()


def test_path_counterexample():
    y = np.tile([0.0, 1.0, -1.0, 0.0], (1, 16, 1))
    y = np.repeat(y[:, :, :, None], 4, axis=-1)
    z = y.copy()
    z[:, 8:] = z[:, 8:, ::-1].copy()
    np.testing.assert_allclose(
        support.interaction(y.reshape(1, 16, 16)),
        support.interaction(z.reshape(1, 16, 16)),
    )
    np.testing.assert_allclose(support.trajectory(y), 0.5)
    np.testing.assert_allclose(support.trajectory(z), -0.5)
    z[:, 8:] += 10
    np.testing.assert_allclose(support.trajectory(z), -0.5)
    q = np.exp(z.reshape(1, 64, 4))
    evidence = support.inspect(q, np.ones(1), 64, np.zeros(1, bool))
    assert evidence["m"][0] > 0 and evidence["zone"][0] < 1e-12


def test_head_shapes():
    frame = torch.randn(4093, 256) * 0.02
    x = toy.four(toy.generate(3, torch.Generator().manual_seed(944)))
    values = x.reshape(-1, 256) @ frame.T
    net = toy.Writer()
    for key in toy.MODES:
        pred = net(values[:, : toy.A], values[:, toy.A :], frame[: toy.A], key)
        assert pred.shape == (3, 4, 2, 64)
        assert pred.shape == toy.teacher(x).shape


def test_roundtrip_and_two_tables():
    gen = torch.Generator().manual_seed(277)
    packets = [toy.generate(128, gen), toy.generate(128, gen)]
    frame = torch.randn(4093, 256, generator=gen) * 0.02
    result = toy.test_model(toy.Writer(), "frozen", frame, packets)
    assert len(result["mixed_nse"]) == len(result["natural_nse"]) == 2
    assert result["mismatched_words"] == 0
    assert result["bytes"] == 17408
