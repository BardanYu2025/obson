import numpy as np
import torch
from src.artificial import candles, encode, snippets, twins
from src.attention import timeline
from src.focus import Joint, lookup, simplex, packed, unpacked
from src.screen import batch
from src.train import loss
from src.transport import encode as comp, decode


def test_address():
    g = torch.Generator().manual_seed(671)
    a = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    assert torch.equal(simplex(2 * a), a)
    for side in [0, 1]:
        for n in (32, 511):
            x, lab, at = twins(12, g, n, side)
            _, loc = lookup(x.float(), a, n)
            assert torch.equal(loc[::2, side], at)
            assert (lab[::2] != lab[1::2]).all()
            twins(12, g, n, side, True)
        x, _, at = snippets(8, g, side)
        assert torch.equal(lookup(x.float(), a, 511)[1][::2, side], at)
        assert torch.equal(x[::2].sum(1), x[1::2].sum(1))


def test_packing():
    x = encode(candles(4, torch.Generator().manual_seed(554)))
    net = Joint()
    z = net.base(x, True)
    w = net.stored(x)
    xx, u, h = net.readback(w)
    assert torch.equal(net.base.read(z), u) and torch.equal(x, xx)
    assert torch.equal(unpacked(w)[0], z)
    assert torch.equal(w[:, 500:], x[:, 500:])
    for row in w.detach().long().numpy():
        assert np.array_equal(decode(comp(row)), row)
    # Negative gap and the maximum possible 10-bit extension.
    for k in (0, 1023):
        code = torch.full((4, 20), k)
        r, got = unpacked(packed(x, z, code))
        assert torch.equal(z, r) and torch.equal(code, got)


def test_gradient():
    torch.manual_seed(14)
    g = torch.Generator().manual_seed(55)
    x = encode(candles(6, g))
    net = Joint()
    a, b = net.focus.objective(x, 13)
    l = loss(net.base, batch(x, 0, g))
    (a + b).backward()
    assert all(t.grad is None for t in net.base.parameters())
    assert net.focus.w.grad.norm() > 0
    assert all(t.grad.norm() > 0 for t in net.focus.encoder.parameters())
    l.sum().backward()
    assert net.base.key.weight.grad.norm() > 0


def test_roles():
    net = Joint()
    g = torch.Generator().manual_seed(119)
    x = encode(candles(32, g))
    p = timeline(x).float()
    with torch.no_grad():
        net.focus.w.copy_(torch.tensor([[0, 2, 0, 0], [0, 0, 2, 0]]))
    a = net.focus.slots(p)[0]
    for i, n in enumerate([32, 511]):
        for side in range(2):
            sign = (-1) ** side
            s = p[:, 511 - n : 511, 1 + side] * sign
            v = s.amax(1)
            truth = (v[:, None] >= sign * p[:, -1, [1 + side, 3]]).long().sum(1)
            assert torch.equal(
                truth,
                (a[:, 6 * i + 2 * side : 6 * i + 2 * side + 2] >= 512).long().sum(1),
            )
    assert torch.equal(a, net.focus.slots(p + 500)[0])
