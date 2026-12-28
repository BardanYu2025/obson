import numpy as np
import torch
from measure import (
    chart,
    inv,
    Axis,
    targets,
    position,
    remote,
    ridge,
    envelope,
    standard,
)
from synthetic import write_read, rankings
from trial import inputs, walk, mirrors
from market import rank, conflict, contrasts

torch.set_num_threads(1)


def test_inverse():
    t = torch.linspace(-100, 100, 317, dtype=torch.float64)
    torch.testing.assert_close(t, inv(chart(t)), rtol=1e-12, atol=1e-13)
    a = Axis(7)
    a.bias.data.normal_()
    x = torch.randn(23, 7)
    meta = torch.tensor([32, 100, 0.25]).expand(len(x), -1)
    out = dict(avg=x.mean(0), rms=x.std())
    z, back = write_read(dict(test=torch.cat([meta, x], 1)), a.matrices(), out, False)
    torch.testing.assert_close(back[:, 3:], x, atol=3e-6, rtol=1e-5)
    assert torch.equal(back[:, :3], meta)
    assert not torch.equal(z["test"], x)


def test_gradient():
    x = torch.randn(17, 5, dtype=torch.float64, requires_grad=True)
    y = torch.randn(17, 6, dtype=torch.float64)
    a = torch.autograd.grad(envelope(x, y), x)[0]
    w = ridge(x, y, 0.001)
    v = x @ w - y
    b = torch.autograd.grad(
        (v - v.mean(0)).square().sum() / len(x) + 0.001 * w.square().sum(), x
    )[0]
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)


def test_reversal():
    x = torch.zeros(2, 32, 4)
    x[:, -1] = torch.tensor([[-1.0, 2.0, -2.0, 1.0], [1.0, 2.0, -2.0, -1.0]])
    assert torch.equal(x.mean(-1)[0], x.mean(-1)[1])
    assert torch.equal(x.sort(-1).values[0], x.sort(-1).values[1])
    y = inputs(x)[0]
    r, d = position(y, y)
    assert r[0, -1] > 0 > r[1, -1]
    torch.testing.assert_close(d[0], d[1], atol=2e-6, rtol=0)
    assert y[0, -1, 0] == -y[1, -1, 0]


def test_simple_rank():
    a = walk(27, 36)
    r = rank(a.numpy())
    y = position(a, a)[0]
    np.testing.assert_allclose(r, y.numpy(), atol=1e-6)
    assert torch.isclose(
        standard(targets(a)).square().sum() / len(a), torch.tensor(1.0)
    )
    y = targets(a)
    np.testing.assert_allclose(
        contrasts(a.numpy(), [8, 16, 32]).var(1).mean(),
        rankings(y, y)["forced_mse"],
        atol=1e-7,
    )


def test_context():
    x = torch.zeros(3, 32, 4)
    x[0, 8:16] = 1
    x[1, 8:16] = -1
    x[2, 16:24] = 5
    assert torch.equal(remote(x)[:, 0], torch.tensor([-1.0, 1.0, 0.0]))
    assert torch.equal(remote(x)[:, 32], torch.tensor([1.0, 1.0, 0.0]))
    assert conflict(np.array([[-0.15, 0, 0.1], [-0.05, 0, 0.8]])).tolist() == [
        True,
        False,
    ]


def test_mirrors():
    v = mirrors(walk(6, 48))
    r = v - v[:, :, :1, :1]
    assert torch.equal(r[:, 0] - r[:, 1] - r[:, 2] + r[:, 3], torch.zeros_like(r[:, 0]))
    a = inputs(r.flatten(0, 1))[0].reshape(6, 4, 32, 4)
    torch.testing.assert_close(
        a[:, 0] - a[:, 1] - a[:, 2] + a[:, 3],
        torch.zeros_like(a[:, 0]),
        atol=1e-5,
        rtol=0,
    )
