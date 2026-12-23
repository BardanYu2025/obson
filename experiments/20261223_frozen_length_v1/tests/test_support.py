import torch
from src.screen import (
    digest,
    create,
    fit,
    fixed_digest,
    slots,
    mass,
    update_terms,
    data,
    ARMS,
    SEEDS,
)
from src.identity import SOURCE, CFG


def test_identity():
    assert set(SOURCE) == {f"{s}-{a}" for a in ARMS for s in SEEDS}
    assert CFG["primary"] == list(ARMS) and ARMS == ("G", "Q")
    assert set(CFG["seeds"]) == set(SEEDS)


def test_frozen():
    net = create(871, "G")
    p = data(16, 48389)
    initialize = fixed_digest(net)
    h = digest(*net.decoder.summary.parameters())
    x = torch.randn(4096, 8)
    y = torch.randn(4096) > 0
    fit(net, x, y, 871, 3)
    assert (
        fixed_digest(net) == initialize
        and digest(*net.decoder.summary.parameters()) != h
    )
    assert torch.isfinite(update_terms(net, p[:2], 199, 5.0, mass(512), 45.0))


def test_slots():
    p = data(16, 63191).repeat((128, 1, 1))
    net = create(872, "Q")
    inds = torch.arange(512).repeat(2)
    x, y = slots(net, p, inds, 4.8)
    assert x.shape == (2048 * 512, 8)
    assert torch.equal(y.view(2048, 512).sum(1), inds.repeat_interleave(2) + 1)
    assert y[0] and not y[1] and y[-1]
