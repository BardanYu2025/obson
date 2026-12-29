import numpy as np
import torch
from cases import D, K, query, packet, bank, views, stream
from study import (
    basis,
    restore,
    saved,
    init,
    reflect,
    order,
    forward,
    batch,
    make_cache,
    mix,
    norm,
)
from model import Model
from ceiling import limit
from screen import positive
from writer import chart


def mock():
    torch.manual_seed(44)
    m = Model().eval().requires_grad_(False)
    return m, m.joint.matrices()


def test_equal():
    x = stream(3, 617, "shock")
    net = mock()
    b = bank(net, x)
    for n in (64, 96, 128, 192, 384, 512):
        for t in (False, True):
            v = views(x, n, t)
            assert torch.equal(x, v[:, 0])
            for crop in (True, False):
                q = v[:, :, -n:] if crop else v
                base = q.flatten(0, 1)
                target = packet(base, bank(net, base)[:, :, 0])[:, 3:]
                actual = query(net, x, b, n, crop, False, t)
                torch.testing.assert_close(
                    actual.flatten(0, 1), target, atol=2.0e-5, rtol=1.0e-5
                )
                assert (base[:, :, 1] >= base[:, :, [0, 3]].amax(2)).all()
                assert (base[:, :, 2] <= base[:, :, [0, 3]].amin(2)).all()


def test_blockmap():
    torch.manual_seed(103)
    x = torch.randn(112, D)
    p = basis(x, 9)
    a = init(14).requires_grad_(False).matrices()
    z = saved(x, p, a)
    assert z.dtype == torch.float32 and z.shape == x.shape
    torch.testing.assert_close(restore(z, p, a), x, atol=1.0e-6, rtol=1.0e-5)
    t = reflect((x.double() - p[0]) / p[1], p[2])
    for q, b in a:
        t = torch.cat([t[:, :K] @ q, t[:, K:]], 1)
        bias = torch.nn.functional.pad(b, (0, D - K))
        t = chart(t - bias) - chart(-bias)
    assert torch.equal(t.float(), z)


def test_no_future():
    net = mock()
    x = stream(4, 781, "walk")
    u = x.clone()
    u[:, :384] += 89
    a = query(net, x, bank(net, x), 128, True, False, True)
    b = query(net, u, bank(net, u), 128, True, False, True)
    assert torch.equal(a, b)
    assert torch.equal(a, query(net, x, bank(net, x), 128, True, False, True))


def test_overlap():
    assert positive()
    v = limit(np.array([[1, -1, 0], [1, 1, 1], [0, 1, 0]]))
    assert v["multiple"] == 2 and v["conflict"] == 1 and v["multi_item_upper"] == 0.8
    a = order(3131, 384, 24)
    assert a.shape == (24, 2, 3, 2, 32) and torch.equal(a, order(3131, 384, 24))


def test_training():
    torch.manual_seed(150)
    x = stream(192, 101, "walk")
    p = basis(packet(x, None, True)[:, 3:], 3)
    cache = make_cache(None, x, None, p, True, True)
    ids = order(100, 192, 6)[0, 0]
    xs, t, base, plain = batch(cache, ids)
    net = init(4)
    m = net.matrices()
    v = forward(m, (xs, t, base, plain), "D")[0]
    compare = []
    for (i, j), n, z in zip(ids, (64, 128, 512), t, strict=True):
        pred = []
        y = saved(packet(x[j], None, True)[:, 3:], p, m).double()
        for temporal in (False, True):
            q = query(None, x[i], None, n, True, True, temporal)
            delta = mix(saved(q, p, m).double())
            pred.append(delta @ y.T)
        compare.append((norm(torch.stack(pred)) * norm(z[[0, 2]])).sum(-1).mean(1))
    torch.testing.assert_close(v, torch.stack(compare), atol=1.0e-6, rtol=1.0e-6)
    v.mean().backward()
    assert (net.weights.grad.norm(dim=(1, 2)) > 0).all()
