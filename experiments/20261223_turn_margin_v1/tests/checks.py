import torch as t
from src.toy import (
    draw,
    maker,
    batchloss,
    build,
    grad,
    B,
    M,
    N,
    merge,
    windows,
    predict,
)
from src.net import masked


def check():
    t.set_num_threads(1)
    model = build(18)
    x, q, a = draw(B + M, maker(817))
    with t.no_grad():
        enc, dec = model
        base = enc(x[:4], a[:4])
        for n in range(1, N + 1):
            v = enc(x[:4, :n], a[:4], False)
            t.testing.assert_close(v[:, 0], base[:, n - 1], atol=5e-5, rtol=5e-5)
        assert t.allclose(base.norm(dim=2), a[:4, None])
        for k in (4, 12):
            z = x.clone()
            z[:, k:] = 0.0
            t.testing.assert_close(
                base[:, :k], enc(z[:4], a[:4])[:, :k], atol=1e-5, rtol=1e-5
            )
        assert masked(t.randn(2, 3), t.zeros(2, 3, dtype=t.bool)).abs().max() == 0
        s, ok, h, e = dec(base[:, 3])
        assert ((h[:, :, 1] >= h[:, :, 0]) & (h[:, :, 2] <= h[:, :, 3])).all()
        for val, val2 in zip((s, h, e), [dec(base[:, 3] * 40)[i] for i in (0, 2, 3)]):
            t.testing.assert_close(val, val2, atol=1e-4, rtol=1e-4)
        ix = windows()
        v = merge(q, ix)
        assert (v >= 0).all() and len(ix[0]) == 120
        t.testing.assert_close(
            v[:, 0], q[:, :2, 1].amax(1) - t.maximum(q[:, 0, 0], q[:, 1, 3])
        )
        r = t.randn(10, 22)
        y = t.randn(10, 4)
        ref = t.linalg.solve(
            (r - r.mean(0)).T @ (r - r.mean(0)) + 0.1 * t.eye(22),
            (r - r.mean(0)).T @ (y - y.mean(0)),
        )
        t.testing.assert_close(
            predict(r, y, r[:5]),
            (r[:5] - r.mean(0)) @ ref + y.mean(0),
            atol=1e-4,
            rtol=1e-4,
        )
    losses = batchloss(model, (x, q, a))
    for l in losses:
        g = grad(l, model[0])
        assert t.isfinite(g).all() and g.norm() > 0
    for p in t.autograd.grad(
        losses[2], list(model[1].parameters()), allow_unused=True, retain_graph=True
    ):
        assert p is None or t.count_nonzero(p) == 0
    losses[0].backward()
    print("Causality, isolated snapshots, OHLC, stop, ridge, gradient tests passed")


if __name__ == "__main__":
    check()
