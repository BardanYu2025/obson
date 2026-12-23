import pytest
import torch
from src.quote import pack, read_pairs, QuoteNet, positive
from src.screen import (
    create,
    common_digest,
    ARMS,
    SEEDS,
    CODES,
    CFG,
    data,
    update_terms,
    assess,
    probe_prefix,
    mass,
    STEPS,
)


def test_contract():
    assert CFG["arms"] == list(ARMS) and CFG["codes"] == list(CODES)
    assert CFG["seeds"] == list(SEEDS) and CFG["steps"] == STEPS
    for seed in SEEDS:
        assert (
            len({common_digest(create(seed, a, c)) for a in ARMS for c in CODES}) == 1
        )


@pytest.mark.parametrize("code", CODES)
def test_support(code):
    # Zero-valued quotes are valid and separated from padding at all lengths.
    p = torch.arange(512)[None, :] <= torch.arange(512)[:, None]
    x = torch.zeros(1, 512, 512, 4, 2 if code == "two" else 1)
    z = pack(x, p, torch.tensor([3500.0]), code)
    assert z.shape == (1, 512, 4096)
    ok, v = read_pairs(torch.from_numpy(z[0].numpy().copy()), 512, code)
    assert torch.equal(ok, p)
    torch.testing.assert_close(
        z.norm(dim=2), torch.full((1, 512), 3500.0), rtol=1e-5, atol=0
    )
    for i in (0, 7, 8):
        bad = z[0, 3].clone()
        bad[i] = float("nan") if i == 7 else 0.0
        with pytest.raises(ValueError):
            read_pairs(bad[None], 512, code)


@pytest.mark.parametrize("code", CODES)
def test_causality_and_independence(code):
    torch.manual_seed(717)
    m = QuoteNet(32, 16, "G", code)
    with torch.no_grad():
        m.encoder.condition.weight.normal_()
    x = torch.randn(2, 32, 4, requires_grad=True)
    a = torch.tensor([5000.0, 12000.0])
    all_z = m.encoder(x, a)
    z = m.encoder(x[:, :19], a, 18)
    torch.testing.assert_close(all_z[:, 18], z[:, 0], atol=0.002, rtol=1e-5)
    _, prices = m.decoder(all_z[:, 18])
    g = torch.autograd.grad(prices[0].sum(), x)[0]
    assert (
        g[1].abs().max() == 0
        and g[0, 19:].abs().max() == 0
        and g[0, :19].abs().sum() > 0
    )
    _, single = m.decoder(z[0].detach().clone())
    torch.testing.assert_close(single[0], prices[0].detach(), rtol=1e-4, atol=0.0001)


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("arm", ARMS)
def test_score(arm, code):
    net = create(871, arm, code)
    assert all("summary" not in k for k in net.state_dict())
    p = data(16, 7313)
    for t in (0, 199, 511):
        net.zero_grad(set_to_none=True)
        loss = update_terms(net, p[:2], t, 5.0, mass(512), 40.0)
        loss.backward()
        assert torch.isfinite(loss)
        assert net.encoder.finish.weight.grad.norm() > 0
        assert all(
            torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None
        )
    a = assess(net, 5.0, p, True)
    assert a["length"] == 1 and len(a["wick"]) == 12
    assert probe_prefix(net, p, 5.0)[200]["length"] == 1


def test_origin_and_tail():
    a = torch.tensor([-10000.0, 0.0, 10000.0], dtype=torch.float64, requires_grad=True)
    t = positive(a)
    x = (t - t.reciprocal()) / 2
    torch.testing.assert_close(x, a)
    torch.testing.assert_close(torch.autograd.grad(x.sum(), a)[0], torch.ones_like(a))


def test_direction_and_slope():
    t = torch.tensor([0.0, 1.0, 1000.0], dtype=torch.double, requires_grad=True)
    x = torch.stack((torch.ones_like(t), t), 1)
    u = x / x.norm(dim=-1, keepdim=True)
    g = torch.stack(
        [torch.autograd.grad(v.sum(), t, retain_graph=True)[0] for v in u.unbind(1)]
    )
    torch.testing.assert_close(g.norm(dim=0), 1 / (1 + t.square()))
    torch.testing.assert_close(
        torch.autograd.grad((u[:, 1] / u[:, 0]).sum(), t)[0], torch.ones_like(t)
    )
