from itertools import product
import numpy as np
import torch
from trial import Write, CONTENT, K, boundary, roles, frame_input
from latent import quartet, world, fit, infer, symbols, trend
from market import kt, bits, counts
from model import relative, restore_quote


def test_path_enumeration():
    x = np.array([[1, -1, 1, 1], [-1, 1, -1, 1]])
    sym = symbols(x)
    par, _ = fit(x, 32, steps=2)
    pi, a, b = par
    post, ll, flow = infer(sym, par, True)
    ref = np.zeros_like(flow)
    for i, s in enumerate(sym):
        hist = np.zeros_like(post[i])
        joint = np.zeros_like(flow)
        norm = 0
        for path in product(range(K), repeat=4):
            p = (
                pi[path[0]]
                * np.prod([b[h, c // 2, c % 2] for h, c in zip(path, s)])
                * np.prod([a[h, k] for h, k in zip(path, path[1:])])
            )
            norm += p
            hist[np.arange(4), path] += p
            for h, k in zip(path, path[1:]):
                joint[h, k] += p
        np.testing.assert_allclose(post[i], hist / norm)
        np.testing.assert_allclose(ll[i], np.log2(norm))
        ref += joint / norm
    np.testing.assert_allclose(flow, ref)


def test_legal_probabilities():
    x = np.array(list(product([-1, 1], repeat=4)))
    for state in (True, False):
        par, _ = fit(x, 341, state, steps=2)
        q, ll = trend(x, par)
        np.testing.assert_allclose(np.exp2(ll).sum(), 1)
        np.testing.assert_allclose(q.sum(2), 1)
        if not state:
            np.testing.assert_allclose(par[1], np.tile(par[0], (K, 1)))


def test_high_low_combination():
    q, x, idx = quartet(16, 100)
    assert (x.sum(1) == 0).all()
    assert (q[:, -1, 3] == 10000.0).all()
    r = np.take_along_axis(x, idx, 1).reshape(-1, 4, 8)
    assert (r[:, [1, 3]].sum(-1) == 0).all()
    level = r[:, 0].sum(1)
    swings = (np.diff(r, axis=2) != 0).sum(2)
    assert np.all(
        (level * (swings[:, 1] - swings[:, 3])).reshape(-1, 4) * [1, -1, -1, 1] > 0
    )


def test_new_writes():
    torch.manual_seed(19)
    c = torch.randn(32, CONTENT)
    h = torch.randn(CONTENT, 32, 32) / 20
    u, q = frame_input(h, c, torch.randn(32, 32, 4))
    w = Write(c, u, q)
    torch.nn.init.normal_(w.f[-1].weight, std=0.1)
    b = w.frame()
    z = w.encode(c, b, "A")
    assert (z - c).abs().max() > 1.0e-4
    torch.testing.assert_close(z @ u, c @ u, atol=1.0e-5, rtol=1.0e-5)
    torch.testing.assert_close(c, w.decode(z, b, "A"))
    assert w.encode(c, b, "P") is c
    w.logits(z, b).square().sum().backward()
    assert w.f[-1].weight.grad.norm() > 0 and w.dirs.grad.norm() > 0


def test_lengths():
    assert abs(kt(np.array([[[1, 1]]]))[0] + 3) < 1e-10
    g = np.zeros((2, 5, 2, 2), int)
    np.testing.assert_allclose(bits(g), 0, atol=1e-10)
    g[0, 0, 0, :] = [2, 1]
    g[0, 4, 0, :] = [1, 3]
    np.testing.assert_allclose(bits(g), bits(g[:, ::-1]))
    s = np.array([[[1, 0, -1, -1], [1, -1, -1, 1]]])
    np.testing.assert_array_equal(counts(s), [[[[1, 0], [0, 0]], [[1, 1], [1, 0]]]])


def test_generation_and_boundary():
    q, s, _, _ = world(8, 3)
    np.testing.assert_array_equal(np.sign(q[..., 3] - q[..., 0]), s)
    x, v, a, b = relative(torch.from_numpy(q), torch.full((8,), 32))
    assert (restore_quote(x, v, a, b) - torch.from_numpy(q)).abs().max() < 0.001
    y = np.zeros((2, 32, 1))
    y[:, 17:] = 1
    np.testing.assert_array_equal(boundary(y)[0], [17, 17])
    assert roles(np.repeat(y, 2, 2), None)[0].shape == (2, 32)


def test_readout_batch():
    import json
    from trial import score, direct

    x = {}
    for name in ("one", "cal", "cal_null", "stable", "wick", "null", "late"):
        s = world(12, 312, "one" if name == "one" else "null")[1]
        x[name] = direct(s)
    _, s, a = quartet(3, 271)
    x["combo"] = direct(s)
    stats = score(x, None, np.full(12, 16), np.ones(12), a)
    assert stats["four"] == 1.0
    json.dumps(stats, default=lambda v: v.item(), allow_nan=False)


def test_no_flat_bridge():
    s = np.array([[[1, 0, 1, 0, -1, 0, 1, 0]]])
    assert counts(s).sum() == 0
    assert abs(bits(np.zeros((1, 16, 2, 2), dtype=np.int64))[0]) < 1e-10
