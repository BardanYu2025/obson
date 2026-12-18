import torch
import numpy as np
from src.measure import match, controls, read
from src.example import tests as events, training, gen
from src.model import Record, objective, codes
from src.screen import evaluate


def test_balanced():
    x, y, ix = events(gen(1), 16)
    f = read(x.double().numpy(), ix)
    q = y.numpy().reshape(16, 2, 96, 4)
    for v in [f, q]:
        body = v - v[..., :1]
        assert np.allclose(body[:, 0, :48], body[:, 1, 48:], atol=2e-5)
        assert np.allclose(body[:, 0, 48:], body[:, 1, :48], atol=2e-5)
    assert (ix[:, 1, 0] - ix[:, 0, 0] >= 256).all()
    for k, a in controls(f, q).items():
        assert np.allclose(a, 1 - controls(f, q[:, ::-1])[k])


def test_no_address_only_solution():
    z = np.broadcast_to(np.arange(96)[None, None, :, None], (10, 2, 96, 1))
    assert (match(z, z, 8) == 0.5).all()
    assert np.allclose(
        codes(torch.tensor(z.copy(), dtype=torch.float32), 12).numpy(),
        codes(torch.tensor(z.copy(), dtype=torch.float32) + 100, 12).numpy(),
    )


def test_invariance():
    torch.manual_seed(38)
    m = Record()
    x, y, mask = training(gen(1))
    a = x[:, 1:].clone()
    b = torch.where(mask[..., None], a, a + 1000)
    assert torch.equal(m(a, True, mask), m(b, True, mask))
    assert torch.allclose(m(a), m(a + 2), atol=0.002)
    assert torch.equal(
        objective(m, "price", x, y, mask), objective(m, "stop", x, y, mask)
    )
    for v in objective(m, "price", x, y, mask):
        assert torch.autograd.grad(v, m.stem.weight, retain_graph=True)[0].norm() > 0


def test_cold_read():
    m = Record()
    x, y, j = events(gen(274), 8)
    y = y.reshape(8, 2, 96, 4)
    for k in ["time", "price", "stop"]:
        a, _ = evaluate(m, k, x, y.flatten(0, 1), j.numpy())
        b, _ = evaluate(m, k, x, y.flip(1).flatten(0, 1), j.numpy())
        assert np.allclose(a, 1 - b)
