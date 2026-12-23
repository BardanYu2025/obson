import torch as t
from src.toy import N, B, M, build, draw, maker, grad
from src.balance import (
    guard,
    Step,
    w,
    valid,
    local,
    shape,
    objectives,
    gradients,
    assign,
    audit,
)
from src.response import batch
from src.runner import price_gate


def check():
    t.set_num_threads(1)
    t.manual_seed(729)
    g = t.randn(3, 100)
    g[1] = 2 * g[0]
    a = t.randn(100)
    v, hit = guard(a, a + g[0], g)
    assert hit
    t.testing.assert_close(v, a, atol=2e-6, rtol=1e-6)
    g = t.eye(3, 5)
    a = t.zeros(5)
    b = t.tensor([1.0, 0.0, -2.0, 1.0, 3.0])
    t.testing.assert_close(guard(a, b, g)[0], t.tensor([0.0, 0.0, 0.0, 1.0, 3.0]))
    assert not guard(a, b.neg().abs().neg(), g)[1]
    p = t.nn.Parameter(t.randn(100))
    opt = t.optim.AdamW([p], lr=0.002, weight_decay=0.0)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=0.00005)
    proposal = Step(100, 10)
    for _ in range(10):
        h = t.randn(100)
        goal = p.detach() + proposal(h)
        p.grad = h.clone()
        t.nn.utils.clip_grad_norm_([p], 1.0)
        opt.step()
        sched.step()
        t.testing.assert_close(goal, p, atol=1e-6, rtol=1e-6)
    assert abs(float(w.sum()) - 1) < 1e-6 and (w[~valid] == 0).all()
    data = draw(B + M, maker(713))
    x, q, _ = data
    t.testing.assert_close(shape(q), x[:, :, 2:])
    p = q[:, None].expand(-1, N, -1, -1)
    assert local(p, q) == 0
    assert local(p + 2, q) < 1e-11
    net = build(901)
    signs = t.randint(0, 2, (B, N, N, 4), generator=maker(887)) * 2.0 - 1
    v = objectives(net, data, signs)
    y, j = batch(net, data, signs)
    t.testing.assert_close(y, v[0])
    t.testing.assert_close(j, v[3])
    G = gradients(net, v)
    t.testing.assert_close(G[0], grad(y, net))
    assert (G.norm(dim=1) > 0).all()
    root = t.nn.utils.parameters_to_vector(net.parameters()).detach()
    y = audit(net, data, root, [root * 0, root * 0])
    t.testing.assert_close(y[0], t.stack(v[:3]))
    t.testing.assert_close(root, t.nn.utils.parameters_to_vector(net.parameters()))
    assign(net, root)
    # A missed stratum cannot be offset with a higher overall score.
    base = dict(length=1.0, joint=0.8, far=0.7, recall=0.95, false=0.05)
    assert not price_gate(base, dict(base, far=0.67, joint=0.99))["far"]
    print(
        "Adam proposal, singular and full rank protection, shape, price, gradients and replay checked"
    )


if __name__ == "__main__":
    check()
