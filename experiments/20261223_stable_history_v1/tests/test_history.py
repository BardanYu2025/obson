import torch
import pytest
from src.equal import calibrate, pool_close
from src.identity import CFG
from src.screen import (
    SEEDS,
    N,
    STEPS,
    BETA,
    ARMS,
    create,
    data,
    digest,
    predict,
    assess,
    update_terms,
    mass,
)


def test_equal():
    p = torch.tensor(
        [
            [
                [3.0, 5.0, 1.0, 4.0],
                [3.0, 6.0, 2.0, 4.0],
                [5.0, 6.0, 4.0, 5.0],
                [5.0, 7.0, 4.0, 5.0],
            ]
        ],
        dtype=torch.double,
    )
    raw = p.clone()
    raw[0, 0, 3] -= 0.01
    fit = calibrate(raw, torch.tensor([4]), p)
    assert fit["balanced"] == 1.0
    y = pool_close(raw, fit["cut"])
    assert (
        y[0, 0, 3] == y[0, 1, 3]
        and y[0, 2, 3] == y[0, 3, 3]
        and y[0, 1, 3] < y[0, 2, 3]
    )
    torch.testing.assert_close(raw[..., 0] / raw[..., 3], y[..., 0] / y[..., 3])
    assert calibrate(raw, torch.tensor([3]), p)["cut"] is None
    raw[0, 0] = torch.nan
    z = pool_close(raw, fit["cut"])
    assert z[:, 0].isnan().all() and z[:, 1:].isfinite().all()


def test_no_breaking_ties():
    p = torch.ones(1, 4, 4)
    p[0, 2:, 3] = 2
    assert calibrate(torch.ones_like(p), torch.tensor([4]), p)["balanced"] == 0.5


def test_initial_and_identity():
    assert CFG["training"] == dict(
        updates=STEPS, batch=2, n=N, width=32, state=4096, beta=BETA
    )
    assert CFG["arms"] == list(ARMS) and list(SEEDS) == CFG["seeds"]
    assert len({digest(*create(663, a).state_dict().values()) for a in ARMS}) == 1
    for a in ARMS:
        m = create(663, a)
        assert m.encoder.basis.change.requires_grad == (a in ("J", "M"))
        assert getattr(m.decoder.attn, "point", False) == (a in ("M", "P"))


@pytest.mark.parametrize("arm", ARMS)
def test_grad_and_score(arm):
    m = create(664, arm)
    p = data(16, 733)
    loss = update_terms(m, p[:2], 199, 5.0, mass(512), 45.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert (m.encoder.basis.change.grad is not None) == (arm in ("J", "M"))
    assert (m.encoder.attn.out.weight.grad is not None) == (arm in ("J", "F"))
    assert m.encoder.write.weight.grad.norm() > 0
    y, k = predict(m, p, 5.0)
    assert y.shape == p.shape
    a = assess(m, 5.0, p, True, 0.1)
    assert len(a["wick"]) == 12 and int((k == 512).sum()) == a["length"] * 16


def test_prefix():
    m = create(663, "F")
    with torch.no_grad():
        m.encoder.attn.out.weight.normal_()
        m.encoder.path.out.weight.normal_()
    x = torch.randn(1, 512, 4, requires_grad=True)
    a = torch.ones(1)
    y = m.encoder(x[:, :201], a, 199)
    z = m.encoder(x[:, :200], a, 199)
    torch.testing.assert_close(y[:, 0], z[:, 0], atol=1e-6, rtol=1e-5)
    g = torch.autograd.grad(y[0, 0, 1], x)[0]
    assert g[:, 200:].norm() == 0 and g[:, :200].norm() > 0
