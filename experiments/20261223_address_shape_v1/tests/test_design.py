import torch
import pytest
from src.net import factors, candle, mass, cost, components, ceiling
from src.frame import Frame, orthogonal, chart, unpack
from src.screen import make, config, terms, assess, probe_prefix, ARMS
from src.identity import SOURCE, CFG
from src.screen import BETA


def test_contract():
    assert CFG["length_coefficient"] == BETA
    assert CFG["short"]["arms"] == list(ARMS)
    for s in (381, 382):
        import hashlib

        m, _, _ = config(s, "B")
        assert (
            hashlib.sha256(
                b"".join(x.numpy().tobytes() for x in m.state_dict().values())
            ).hexdigest()
            == SOURCE[str(s)][0]
        )


@pytest.mark.parametrize("arm", ARMS)
def test_arm(arm):
    net, pool, (u, r) = config(381, arm)
    p, length = terms(net, pool[0], u, None if arm in ("B", "R") else r, mass(32))
    (p + BETA * length).backward()
    assert all(
        torch.isfinite(t.grad).all() for t in net.parameters() if t.grad is not None
    )
    assert net.encoder.write.weight.grad.norm() > 0
    result = assess(net, u, pool[1], True)
    assert len(result["wick"]) == 10
    assert probe_prefix(net, pool[1], u)[32]["joint"] == result["joint"]


def test_future_and_serialization():
    torch.manual_seed(1)
    m = Frame(32, 32, 1, "J")
    with torch.no_grad():
        for t in m.parameters():
            t.add_(0.008 * torch.randn_like(t))
    p = make(4, 32, 401)
    x, _, a = factors(p, 6)
    x.requires_grad_()
    batch = m.encoder(x, a)
    z = m.encoder(x[:, :17], a, 16)[:, 0]
    assert z.shape == (4, 256)
    torch.testing.assert_close(batch[:, 16], z, atol=0.001, rtol=1e-5)
    torch.testing.assert_close(z.norm(dim=1), a.float())
    scores, _, prices, _ = m.decoder(z, True)
    back = torch.from_numpy(z[1:2].detach().numpy().copy())
    alone = m.decoder(back)
    torch.testing.assert_close(scores[1], alone[0][0], atol=0.0001, rtol=1e-4)
    torch.testing.assert_close(prices[1], alone[2][0], atol=0.0001, rtol=1e-4)
    grad = torch.autograd.grad(batch[:, 16, 3].sum(), x)[0]
    assert grad[:, 17:].abs().max() == 0 and grad[:, :17].abs().sum() > 0


def test_full():
    torch.manual_seed(109)
    m = Frame(512, 32, 381, "J")
    p = make(1, 512, 377)
    x, q, a = factors(p, 6)
    for j in (0, 94, 199, 511):
        z = m.encoder(x[:, : j + 1], a, j)
        assert z.shape == (1, 1, 4096)
        out = m.decoder(z[:, 0], True)
        f, g = components(out, z, q, a, j, 512, 6, mass(512), 40.0)
        assert torch.isfinite(f + g)
        (512 * (f + BETA * g)).backward()
        assert m.encoder.write.weight.grad.norm() > 0
        m.zero_grad(set_to_none=True)


def test_identity():
    torch.manual_seed(431)
    for n in (32, 512):
        a = orthogonal(n, 99).double()
        x = torch.randn(3, 4, n, 8, dtype=torch.float64) * 13
        v = x - x.mean(-1, keepdim=True)
        z = chart(x, torch.tensor([1.0, 5000.0, 999.0]), a)
        result = unpack(z.flatten(0, 1), a.T).view_as(x)
        torch.testing.assert_close(v, result, atol=2e-5, rtol=1e-6)
        assert abs(float(mass(n).sum()) - 1) < 1e-6


def test_shape_and_missing():
    e = torch.tensor([10.0, 9.0, 10.0, 10.0], requires_grad=True)
    d = torch.autograd.grad(candle(e, 12), e)[0]
    assert d[1] < 0 and abs(float(d.sum()) - 0.25) < 1e-5
    assert torch.equal(candle(torch.ones(4) * 11, 12), cost(torch.tensor(11.0), 12))
    # One row, two bars. The missing one pays the cap and its own backup.
    weight = torch.zeros(2, 2)
    weight[1, 0] = 1
    fake = torch.ones(1, 2, 4)
    out = (torch.ones(1, 2), torch.tensor([[True, False]]), fake, fake * 3)
    f, _ = components(
        out,
        torch.ones(1, 1, 1),
        torch.zeros(1, 2, 4),
        torch.ones(1),
        1,
        2,
        5,
        weight,
        12,
    )
    assert f == ceiling(12) + 1 + cost(torch.tensor(3.0), 12)
