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
    assert z.shape == (3, 512, 4) and z[..., 1:].std() > 0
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
        at["total"] == 6319623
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
    assert len(audit["trunk_norm"]) == len(WEIGHTS) == 7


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


def test_visible_spread():
    from src.sequence import process

    x = torch.randn(2, 512, 3, dtype=torch.double)
    y = x.clone()
    keep = torch.arange(512) % 8 < 4
    y[:, ~keep] += torch.randn_like(y[:, ~keep]) * 20
    for a, b in zip(process(x, True, keep), process(y, True, keep)):
        assert torch.equal(a, b)
    v = torch.randn(2, 512, 3, dtype=torch.double)
    for a, b in zip(process(v, True), process(v + 12.0, True)):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
    initial = Learner()
    alternate = Learner(with_spread=True)
    alternate.load_state_dict(initial.state_dict())
    items = batch(np.random.default_rng(87873), 3)
    l1, l2 = initial.losses(*items), alternate.losses(*items)
    assert torch.equal(l1[[0, 1, 2, 6]], l2[[0, 1, 2, 6]]) and not torch.equal(
        l1[3:6], l2[3:6]
    )


def test_empty_half_windows():
    from src.sequence import process

    inp = batch(np.random.default_rng(189114), 4)
    _, _, k = views(inp[1], inp[2])
    m = torch.randn(2, 512, 3, dtype=torch.double)
    for a, b, c in zip(
        process(m, True, k), process(m, True, ~k), process(m, True, paired=k)
    ):
        assert a.shape == b.shape == c.shape and torch.isfinite(a + b + c).all()
    assert process(m, True, k)[0].shape[1] == 91
    model = Learner(with_spread=True)
    step(
        model,
        torch.optim.AdamW(model.parameters(), lr=0.0015, foreach=False),
        inp,
        True,
    )
