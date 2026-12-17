import numpy as np
import torch
import pytest
from src.memory import Encoder, MODES
from src.targets import samples, bands, Tasks, change, truth
from src.prove import construct, kernels
from src.evaluate import evaluate, examples, refs, summary, test_data as fake
from src.run import step, restore
from src.relative import restore as inverse, relative

torch.set_num_threads(2)


def test_construct():
    out = construct()
    assert out["linear_rank"] == 512
    _, p = kernels()
    assert np.allclose(p.sum(-1), 1) and (p[-1] == 1 / 512).all()


def test_reversible_input_and_delta():
    old, x, _, _ = samples(np.random.default_rng(111), 4)
    x, old = x.double(), old.double()
    assert torch.allclose(change(old, x), truth(x).sum(1) - truth(old).sum(1))
    q = inverse(x.numpy(), np.array([10.0, 25.0, 170.0, 201.0]))
    assert np.max(abs(relative(q) - x.numpy())) < 1e-8
    v = truth(x)
    assert torch.allclose(sum(s.square().sum() for s in bands(v)), v.square().sum())


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_same_endpoint(mode):
    torch.manual_seed(3)
    net = Encoder(d=8, heads=1).double()
    x = torch.randn(1, 514, 4, dtype=torch.double)
    out = net.stream(x, mode)
    for j in range(3):
        assert torch.allclose(
            out[:, 511 + j], net(x[:, j : j + 512], mode), atol=1e-10, rtol=0
        )
    with pytest.raises(ValueError):
        net(x, mode)
    a = x[:, :512].clone()
    mask = torch.ones(1, 512, dtype=torch.bool)
    mask[:, 140:150] = False
    z = net(a, mode, mask)
    a[:, 140:150] = 1e4
    a[:, 150, 0] = 3.0e4
    a[:, 0, 0] = 3.0e4
    assert torch.equal(z, net(a, mode, mask))
    assert not torch.equal(z, net(a, mode))


def test_smoke():
    cfg = dict(d=16, heads=2)
    x = samples(np.random.default_rng(9991), 3)
    s = fake(17, 24)[0]
    a, b = fake(730, 16)
    for m in MODES:
        net = Tasks(**cfg)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        row, audit = step(net, opt, x, m, True)
        assert (
            len(row) == len(audit["cosine"]) == 7 and min(audit["weighted_norms"]) > 0
        )
        assert restore(net, opt, x[1], m, cfg)["equal"]
        batch = (s, a, b, examples(2))
        data = evaluate(net, m, batch, True)
        assert data["read"].shape == (16, 8)
        assert data["probe"].shape == (16, 10)
        assert np.isfinite(summary(data)["far"])
        assert refs(batch)["retrieval"].shape == (3, 2)
