import torch as t
from src.response import batch, response, N, B, M, maker, draw, build


def check():
    t.set_num_threads(1)
    x, _, _ = draw(2, maker(99))
    x.requires_grad_()
    signs = t.randint(0, 2, (2, N, N, 4), generator=maker(60)) * 2.0 - 1
    j = t.arange(N)
    i = (j[:, None] - j).clamp_min(0)
    o, c, u, l = x.unbind(-1)
    price = t.stack([o, t.maximum(o, c) + u, t.minimum(o, c) - l, c], -1)
    h = price[:, i].flatten(0, 1)
    active = (j[:, None] >= j).repeat(2, 1)
    assert response(x, h, h * 0, active, signs) < 1.0e-11
    assert response(x, h * 0, h, ~active, signs) < 1.0e-11
    cost = response(x, h * 0, h * 0, active, signs)
    assert cost > 0.05
    a = build(201)
    data = draw(B + M, maker(89))
    r = t.randint(0, 2, (B, N, N, 4), generator=maker(77)) * 2.0 - 1
    val, aux = batch(a, data, r)
    p = a[1].out.bias
    g = t.autograd.grad(aux, a[0].write.weight, retain_graph=True)[0]
    assert g.norm() > 0 and t.isfinite(g).all()
    (val + 0.4 * aux).backward()
    assert p.grad is not None
    print(
        "identity, full fallback, flat response and second order backward checks passed"
    )


if __name__ == "__main__":
    check()
