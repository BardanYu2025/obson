import torch
import numpy as np
from record import Change, repeat, objective
from trial import scores, local
from market import prediction, marks
from quiz import episodes, order, level, CLASSES
from paths import raw


def test_maps():
    torch.manual_seed(427)
    v = torch.randn(120, 23)
    v[:, 15:] = 0
    z = Change(v)
    with torch.no_grad():
        for p in z.parameters():
            p.normal_(0, 0.4)
    m = z.maps()
    assert (m[0] @ m[0].transpose(1, 2) - z.eye).abs().max() < 1e-12
    torch.testing.assert_close(z.undo(z(v, m), m), v, rtol=0, atol=1e-5)


def test_train():
    x = repeat(4, 109).flatten(1)
    a, b = Change(x), Change(x, True)
    za, zb = a(x, a.maps()), b(x, b.maps())
    assert torch.equal(za, zb)
    for z, m in ((za, a), (zb, b)):
        objective(z, 18, False).backward()
        assert torch.isfinite(m.gain.grad).all() and m.gain.grad.norm() > 0
        assert (m.bend.grad.norm().item() == 0) == m.linear
    assert not torch.equal(x[:3], x[3:6])


def test_qualify():
    q = repeat(4, 812)
    assert (q[:, 1:, 0] == q[:, :-1, 3]).all()
    assert (q[:, :, 1] >= q[:, :, [0, 3]].amax(-1)).all() and (
        q[:, :, 2] <= q[:, :, [0, 3]].amin(-1)
    ).all()
    for fn in [order, level]:
        t = episodes(8, 461, fn)
        y = fn(t.reshape(-1, 4, 8, 4)).reshape(8, 3, 3, 4)
        assert (y * y[..., :1] == CLASSES).all()
        assert torch.allclose(raw(t)[:, 1:, 0], raw(t)[:, :-1, 3])


def test_ties_and_keys():
    x = torch.ones(45, 4)
    assert abs(scores(x)["avg"] - 1 / 3) < 1e-8
    assert scores(torch.eye(3).repeat(15, 1))["avg"] == 1.0
    y = np.array(
        [
            [[2, 4, 1, 3], [3, 5, 3, 4], [4, 5, 4, 4]],
            [[2, 5, 2, 3], [3, 4, 1, 2], [2, 5, 2, 4]],
        ]
    )
    assert marks(y).tolist() == [-1, 0]
    assert (prediction(CLASSES.numpy()[..., None]).argmax(1) == np.arange(3)).all()


def test_score_agreement():
    x = repeat(5, 22)
    y = x.view(-1, 4, 8, 4)
    a = prediction((y[..., 3] - y[..., 0]).double().numpy())
    b = local(x)["increments"].numpy()
    np.testing.assert_allclose(b, a - a.mean(1, keepdims=True), atol=1e-6)
