from trial import build, walk, inputs, label, step, optim, target, digest
from model import reference
from probe import parts, compose, boards, bottleneck, fit
from screen import pooled
from market import matrix
from measure import train, standard, targets, Axis
import numpy as np
import torch
import json
from checks import ROOT

torch.set_num_threads(1)


def test_algebra():
    x = inputs(walk(30, 176))[0]
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    d, _ = reference(x, mask, "local")
    local = torch.cat((d[:, :, :1], d[:, :, 1:] + d[:, :, :1]), -1)
    direct = x - x[:, :, 3:].roll(1, 1)
    direct[:, 0] = x[:, 0]
    torch.testing.assert_close(local, direct)
    torch.testing.assert_close(
        torch.tensor(matrix(32)) @ x.double().flatten(1).T,
        direct.double().flatten(1).T,
        atol=2e-6,
        rtol=1e-5,
    )
    mask[:, :5] = False
    assert not reference(x, mask, "dual")[1][:, 5].any()
    for k in ["position", "innovation"]:
        a = pooled(x, k)
        assert a.shape == (30, 4 * (32 + 31 + 29 + 25))
        torch.testing.assert_close(a.square().sum(1).mean(), torch.tensor(1.0))


def test_model():
    x = inputs(walk(32, 357))[0]
    y = target(x)
    assert set(y.shape) == {32, 2, 3, 4}
    z = {}
    for k in ("level", "local", "dual"):
        net, h = build(1811)
        assert [digest(net), digest(h)] == json.loads(
            (ROOT / "configs/parent.json").read_text()
        )["1811"]["initial"]
        net.set_reference(k)
        z[k] = net.hidden(x, torch.ones(x.shape[:2], dtype=torch.bool)).detach()
        u = step(net, h, optim(net, h), x, y, 1, False)
        assert (net.gap_axis.abs().sum() > 0).item() == (k == "dual")
        assert u.isfinite().all()
    assert torch.equal(z["level"], z["dual"])
    assert not torch.equal(z["level"], z["local"])


def test_read():
    q = walk(256, 36)
    b = label(q)
    assert torch.equal(compose(parts(q)).sign(), b)
    exact, f = boards(b)(b)
    assert all(
        exact[k] == 1.0
        for k in ("joint", "hit", "reject", "balanced", "ordering", "separable")
    )
    inv, _ = boards(b)(-b)
    assert inv["joint"] == inv["ordering"] == 0.0
    z = q.flatten(1)
    for signal in [
        fit(z, b.flatten(1), z).reshape_as(b),
        *bottleneck(z, b, z, 234, steps=3).values(),
    ]:
        metric, v = boards(b)(signal)
        assert v.shape == f.shape and 0 <= metric["joint"] <= 1
    rows = torch.arange(16).reshape(4, 4).float()
    metrics, _ = boards(b)(rows.expand_as(b))
    assert metrics["joint"] == 0 and metrics["ordering"] == 0.5
