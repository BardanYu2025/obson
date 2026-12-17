import numpy as np
import torch
from src.sequence import Sequence, Learner, WEIGHTS, scan, path, views
from src.synthetic import train_batch
from src.probe import tasks
from src.run import counts, LARGE, step, batch

torch.set_num_threads(2)


def x():
    return train_batch(np.random.default_rng(108), 3)[1]


def test_carry_stability():
    torch.manual_seed(8934)
    h = torch.randn(3, 512, dtype=torch.double)
    k = torch.randn_like(h).tanh() * 0.25
    k[0] = 0.25
    k[1] = -0.25
    s = scan(h, k)
    u = torch.zeros(3, dtype=torch.double)
    for i in range(512):
        u = h[:, i] - k[:, i] * u
        torch.testing.assert_close(u, s[:, i], rtol=0, atol=1e-13)
    noise = torch.randn_like(h) * 1e-5
    assert (scan(h + noise, k) - s).abs().max() <= noise.abs().max() * 4 / 3 + 1e-12


def test_all_targets_without_zero_semantics():
    model = Sequence()
    model.correction.weight.data.zero_()
    model.correction.bias.data.zero_()
    data = x()
    z = model(data)
    assert z.shape == (3, 512, 8) and z[..., 1:].std() > 0
    p = data[..., :2].sum(-1).cumsum(1)
    assert torch.equal(z[..., 0], p)
    v = path(p)
    for i in range(497):
        u = p[:, i : i + 16]
        torch.testing.assert_close((u - u.mean(1, keepdim=True)).asinh(), v[:, i])
    torch.testing.assert_close(data, model.inverse(z), atol=1e-10, rtol=0)


def test_refit_random_weights():
    for temporal in [True, False]:
        model = Sequence(shuffle=not temporal)
        data = x()
        z = model(data)
        y = model.inverse(
            torch.from_numpy(
                np.frombuffer(z.detach().numpy().tobytes(), dtype="<f8")
                .copy()
                .reshape(z.shape)
            )
        )
        torch.testing.assert_close(y, data, atol=1e-9, rtol=0)
        assert torch.allclose(y[:1], model.inverse(z[:1]), rtol=0, atol=1e-9)


def test_masks():
    data = x()
    k = torch.arange(64) % 2
    a, b, ma = views(data, k)
    changed = data.clone()
    changed[:, ~ma] = 900
    assert torch.equal(a, views(changed, k)[0])
    assert not a[:, ~ma].any() and not b[:, ma].any()
    assert not a[:, ::4, 0].any() and not b[:, ::4, 0].any()
    q, ix, _ = tasks(47, 4)
    assert (q[np.arange(len(q))[:, None], ix] == 0).all()


def test_jacobian_paths_and_size():
    at = counts(Sequence(**LARGE))
    assert (
        at["total"] > 6319623
        and at["timing"] > 2000000
        and at["layers"] > 0.99 * at["total"]
    )
    m = Learner()
    _, audit = step(
        m,
        torch.optim.AdamW(m.parameters(), lr=0.0001),
        batch(np.random.default_rng(673), 3),
        True,
    )
    assert len(audit["trunk_norm"]) == len(WEIGHTS) == 8


def test_no_block_seam():
    from src.sequence import Layer

    m = Layer(24, 1, 0).double()
    h = torch.randn(2, 512, 24, dtype=torch.double)
    a = m(h)
    shifted = m(h.roll(1, 1))
    torch.testing.assert_close(a[:, 1:-2], shifted[:, 2:-1])
    u = h.clone()
    u[0, 15, 0] += 3.0
    assert (a[0, 16] - m(u)[0, 16]).norm() > 0


def test_boundary_lattice_and_no_clipping():
    from src.probe import quote_readback
    import pytest
    from src.relative import restore

    v = np.zeros((1, 512, 4))
    v[0, 0, 2] = -1.0e-13
    anchor = np.array([100000.0])
    with pytest.raises(ValueError):
        restore(v, anchor)
    assert (np.rint(quote_readback(v, anchor) * 10000) == 1.0e9).all()
    v[0, 0, 2] = -1.0e-4
    assert np.rint(quote_readback(v, anchor)[0, 0, 1] * 10000) < 1.0e9


def test_schedule_and_population_solution():
    from src.sequence import distribution_score

    net = Sequence()
    for a in net.parameters():
        a.data.zero_()
    for side, region in enumerate((slice(0, 8), slice(9, 17))):
        net.linear.data[side, region] = 1 / (8 * 3)
        net.quad.data[side, :, region] = (
            torch.eye(8, dtype=torch.double) - torch.ones(8, 8, dtype=torch.double) / 8
        ) / (8**0.5 * 3)
    data = x()
    z = net(data)
    r = data[..., :2].sum(-1)
    y = r.unfold(1, 17, 1)
    m = torch.stack((y[..., :8], y[..., 9:]), -2)
    target = torch.cat((m.mean(-1), (0.04 + m.var(-1, correction=0)).log()), -1)
    torch.testing.assert_close(z[:, 8:-8, 4:], target, rtol=0, atol=1.0e-12)
    torch.testing.assert_close(net.inverse(z), data, rtol=0, atol=1.0e-10)
    assert torch.equal(z[..., 0], r.cumsum(1))
    assert torch.autograd.grad(distribution_score(z, data), z)[0].abs().max() < 1.0e-12


def test_retrieval_excludes_price_and_lift():
    from src.probe import comparison, probe
    from src.questions import frames

    a, b = dict(frames(5427, 3)), dict(frames(650145, 6))

    class Changed(Sequence):
        def forward(self, x):
            z = super().forward(x)
            z[..., :4] = float("nan")
            return z

    m = Changed()
    ref = Sequence()
    ref.load_state_dict(m.state_dict())
    assert comparison(m, a, b)[0] == comparison(ref, a, b)[0]
    assert (
        probe(m, tasks(4, 11), tasks(5, 9)).tolist()
        == probe(ref, tasks(4, 11), tasks(5, 9)).tolist()
    )


def test_matching_order_and_filter():
    a = Sequence()
    b = Sequence(shuffle=True)
    with torch.no_grad():
        for x1, x2 in zip(a.parameters(), b.parameters(), strict=True):
            x2.copy_(x1)
    y = x()
    f1 = a(y.index_select(1, b.order)).index_select(1, b.undo)
    f2 = b(y)
    torch.testing.assert_close(f1[..., 1:], f2[..., 1:], atol=1.0e-12, rtol=0)
    a.filter_only = True
    assert not torch.equal(a(y)[..., 4:], f1[..., 4:])
