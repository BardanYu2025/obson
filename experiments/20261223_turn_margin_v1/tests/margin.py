import torch as t
from src.runner import edge_cost, bundle
from src.balance import gradients, Step, valid
from src.response import batch
from src.toy import N, B, M, build, draw, maker

t.set_num_threads(1)
x = t.ones((B, N, N - 1), requires_grad=True)
d = t.ones((B, 1, N - 1))
u, m, s = edge_cost(d, x)
assert abs(u.item() - 0.5) < 1e-6 and abs(m.item() - 0.5) < 1e-6 and not s.requires_grad
d[0, 0, 0] = 0.0
u, m, s = edge_cost(d, x)
g = t.autograd.grad(m, x)[0]
assert (g[:, ~valid[:, 1:]] == 0).all() and g[0, -1, 0] > g[1, -1, 0]
q = build(117)
data = draw(B + M, maker(119))
sign = t.randint(0, 2, (B, N, N, 4), generator=maker(201)) * 2.0 - 1
v, s = bundle(q, data, sign)
a, j = batch(q, data, sign)
t.testing.assert_close(a, v[0])
t.testing.assert_close(j, v[1])
G = gradients(q, v)
assert (G.norm(dim=1) > 0).all()
v = Step(G.shape[1], 3)(G[0] + G[3] + 0.4 * G[1])
assert t.isfinite(v).all() and v.norm() > 0
print("Adaptation, visibility, shared primary and response, gradient checks passed")
