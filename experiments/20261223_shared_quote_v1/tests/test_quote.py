import torch
import pytest
from src.quote import QuoteNet
from src.screen import (
    create,
    ARMS,
    SEEDS,
    BETA,
    STEPS,
    N,
    digest,
    data,
    assess,
    probe_prefix,
    update_terms,
    mass,
)
from src.identity import CFG


def test_contract():
    assert CFG["seeds"] == list(SEEDS) and CFG["arms"] == list(ARMS)
    assert CFG["beta"] == BETA and CFG["updates"] == STEPS and CFG["n"] == N
    assert len({digest(*create(871, a).state_dict().values()) for a in ARMS}) == 1


@pytest.mark.parametrize("a", ARMS)
def test_terms(a):
    net = create(871, a)
    p = data(16, 15028)
    value = update_terms(net, p[:2], 199, 5.0, mass(512), 45.0)
    value.backward()
    assert torch.isfinite(value)
    assert net.encoder.finish.weight.grad.norm() > 0
    assert (net.encoder.condition.weight.grad is None) == (a == "Q")
    stats = assess(net, 5.0, p, True)
    assert len(stats["wick"]) == 12
    assert probe_prefix(net, p, 5.0)[512]["joint"] == stats["joint"]


@pytest.mark.parametrize("a", ARMS)
def test_history(a):
    torch.manual_seed(1011)
    net = QuoteNet(32, 16, a)
    net.encoder.condition.weight.data.normal_()
    x = torch.randn(2, 32, 4)
    x[:, 4, 3] = x[:, 2, 3]
    x.requires_grad_()
    anchor = torch.ones(2) * 4200
    z = net.encoder(x, anchor)
    sub = net.encoder(x[:, :14], anchor, 13)
    torch.testing.assert_close(z[:, 13], sub[:, 0], rtol=1e-4, atol=0.005)
    assert torch.autograd.grad(z[:, 13, 8].sum(), x)[0][:, 14:].count_nonzero() == 0
    state = torch.from_numpy(z[:, 13].detach().numpy().copy())
    scores, ok, y, _ = net.decoder(state)
    torch.testing.assert_close(y[1], net.decoder(state[1:2])[2][0])
    if a != "L":
        torch.testing.assert_close(y[:, 9, 3], y[:, 11, 3], rtol=0, atol=0)
    else:
        assert not torch.equal(y[:, 9, 3], y[:, 11, 3])
