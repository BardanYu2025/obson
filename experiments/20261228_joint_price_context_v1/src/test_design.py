import torch
import numpy as np
from trial import (
    walk,
    inputs,
    mirrors,
    interaction,
    project,
    step,
    mae,
    target,
    optim,
    build,
    serialize,
    digest,
    CONTENT,
    N,
)
from study import score, unit_stats
from market import targets, quota


def test_numpy_vs_brute():
    for k in (4, 8, 32):
        q = np.random.default_rng(277).integers(-6, 7, (3, k * 16, 4))
        d, m, t = targets(q).transpose(1, 0, 2, 3)
        v = q.reshape(len(q), 16, -1)
        avg = np.abs(v[:, :8, None, :, None] - v[:, None, 8:, None, :]).mean((-1, -2))
        h = np.eye(8) - np.ones((8, 8)) / 8
        np.testing.assert_allclose(d, avg, atol=1e-12)
        np.testing.assert_allclose(m, h @ avg @ h, atol=1e-12)
        u = q.reshape(3, 16, k, 4).mean(-1)
        z = u[:, :, :, None] - u[:, :, None, :]
        np.testing.assert_allclose(
            t, (z[:, :8, None] * z[:, None, 8:]).mean((-2, -1)) / 2, atol=1e-12
        )


def test_cross():
    x = np.zeros((1, 16, 4))
    x[0, :2, 1] = [2, 4]
    x[0, 8:10, 1:3] = [[3, 1], [5, 3]]
    assert quota(x, 16).item() == 1
    x[0, 8, 1] = 2
    assert quota(x, 16).item() == 0


def test_axes():
    q = walk(17, 152)
    v = mirrors(q).flatten(0, 1)
    x, mask, anchor, sc = inputs(v)
    assert sc.reshape(-1, 4).std(1).max() < 1e-6
    torch.testing.assert_close(
        interaction(x.reshape(17, 4, N, 4)), torch.zeros(17, N, 4), atol=1e-6, rtol=0
    )
    labels = target(x).reshape(17, 4, 2, 3, 4, 4)[:, :, 1]
    torch.testing.assert_close(
        interaction(labels)[:, 2], labels[:, 0, 2], atol=1e-6, rtol=1e-6
    )
    assert labels[:, :, 1].sum(-1).abs().max() < 1e-5
    assert labels[:, :, 1].sum(-2).abs().max() < 1e-5
    assert bool(mask.all()) and bool((anchor > 0).all())


def test_projection():
    z = torch.zeros(11)
    a, b, c = torch.randn(3, 11)
    for p, q in [(a, b), (a, -a), (a, a), (z, a), (b, z)]:
        e = project(p, q, c)
        assert abs(float(p.double() @ e)) < 1e-12
        assert float(q.double() @ e) < 1e-12
        assert e.norm() <= 0.25 * c.double().norm() + 1e-12
    # Clipping before adaptive scaling alone can change this inner product.
    assert (
        torch.dot(
            torch.tensor([1.0, 1.0]),
            torch.tensor([1.0, -1.0]) * torch.tensor([1.0, 5.0]),
        )
        < 0
    )


def test_isolated():
    q = walk(11, 290)
    x = inputs(q)[0]
    models = []
    for send in (False, True):
        m, h = build(294)
        assert m.joint.fold[0].shape == (64, 32)
        assert h.in_features == CONTENT == 253
        a = step(m, h, optim(m, h), x, target(x), 1, send)
        models.append((m, h, a))
    a, b = models
    assert digest(a[1]) == digest(b[1])
    assert digest(a[0].reader) == digest(b[0].reader)
    assert digest(a[0].encoder) != digest(b[0].encoder)
    assert digest(a[0].joint) != digest(b[0].joint)
    assert b[2][2] > 0 and b[2][4] < 0
    assert abs(b[2][3]) < 1e-4
    assert torch.equal(a[2][:2], b[2][:2])


def test_price_and_short_history():
    q = walk(9, 71)
    x, valid, o, s = inputs(q)
    model, _ = build(729)
    mats = model.joint.matrices()
    h = model.hidden(x, valid)
    c = model.joint.pack(h, mats)
    y = model.decode(serialize(c), mats, valid)
    assert (y[:, 0, 0] == 0).all()
    assert (mae(y, y) == 0).item()
    price = model.recover(
        serialize(torch.cat([torch.full((9, 1), N), o[:, None], s[:, None], c], 1)),
        mats,
    )
    torch.testing.assert_close(
        (torch.log(price / 100) * 1e4).float(),
        s[:, None, None] * y,
        atol=2e-6,
        rtol=1e-5,
    )
    lens = torch.arange(1, 10)
    q1 = 100 * torch.exp(q.double() / 1e4)
    q2 = q1.clone()
    q2[:, :-9] = 3333.0
    assert torch.equal(model.record(q1, lens, mats), model.record(q2, lens, mats))


def test_smoke():
    net, head = build(17)
    cal = walk(128, 301)
    s = score(net, head, cal, walk(128, 302), *unit_stats(walk(64, 303)))
    assert s["transfer"]["parents"] > 0 and len(s["distance"]) == 2
