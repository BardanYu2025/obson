"""Synthetic prices and scores only. Reproduce the arithmetic, not a real checkpoint."""

from types import SimpleNamespace
import numpy as np
import torch
import pytest
from src.model import path, legacy_directed, directed, observe_path
from src.incident import Observe, inspect_paths, legacy_scores, diagnose, replay
from src.preflight import oracle
from src.identity import read
from src.train import initialize
from src import incident


def mask(n):
    d = torch.arange(n)[None, :] - torch.arange(n)[:, None]
    return torch.stack([d > 0, d > 1])


def derivative(x, fn):
    a = x.clone().requires_grad_()
    y = oracle(a) if fn is oracle else fn(a, mask(a.shape[-1]))
    w = torch.linspace(-1, 1, y.numel(), dtype=a.dtype).view_as(a)
    return y.detach(), torch.autograd.grad((y * w).sum(), a)[0]


def test_failure_and_fix():
    net = torch.nn.Identity()
    t = torch.zeros(1, 1, 5, 5)
    t[0, 0, 1, 2] = 8.0
    for r in [88.0, 90.0, 104.0, 120.0, 250.0]:
        t[0, 0, 0, 4] = r
        old = Observe(True)
        with inspect_paths(net, old):
            y, g = derivative(t, path)
        if r == 90:
            assert y[0, 0, 0, 2] == 8.0 and not torch.isfinite(g).all()
        if r > 104:
            assert torch.isnan(y[0, 0, 0, 2])
        assert old.summary()["local_failures"] > 0
        new = Observe(False)
        with inspect_paths(net, new):
            u, v = derivative(t, path)
        assert new.summary()["local_failures"] == 0
        ref, d = derivative(t.double(), oracle)
        torch.testing.assert_close(u.double(), ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(v.double(), d, atol=2e-5, rtol=2e-5)
    assert observe_path.get() is None


def test_prefixes_never_use_other_endpoints():
    for n in (1, 2, 3, 13):
        x = torch.randn(2, 3, n, n)
        actual = derivative(x, directed)
        previous = derivative(x, legacy_directed)
        assert all(torch.equal(a, b) for a, b in zip(actual, previous))
    n = 13
    x = torch.randn(2, 3, n, n, dtype=torch.float64)
    # Every earlier endpoint needs its own independent range of exponents.
    x[0, 0, 0] = torch.arange(n) * 150.0
    x[0, 1, -1] = torch.arange(n) * -95.0
    x[1, 1, 0] = torch.arange(n) * 32.0
    x[1, 2, 2, 3:] = -500.0
    y, g = derivative(x, path)
    z, r = derivative(x, oracle)
    torch.testing.assert_close(y, z, atol=1e-9, rtol=1e-10)
    torch.testing.assert_close(g, r, atol=1e-9, rtol=1e-10)
    assert torch.isfinite(g).all()


def test_full_length():
    n = 512
    x = torch.randn(1, 1, n, n)
    x[0, 0, 0, 1:] = torch.linspace(-150.0, 1200.0, 511)
    x[0, 0, 511, 0:511] = torch.linspace(200.0, -300.0, 511)
    u, g = derivative(x, path)
    assert torch.isfinite(u).all() and torch.isfinite(g).all()
    for a, b in ((0, 2), (0, 325), (0, 511), (511, 29), (511, 509)):
        k = torch.arange(min(a, b) + 1, max(a, b))
        s = x.double()[0, 0]
        expected = torch.softmax(s[a, k], -1) @ (s[a, k] + s[k, b] - s[k, k] - s[a, b])
        torch.testing.assert_close(
            u[0, 0, a, b].double(), expected, atol=0.001, rtol=0.0001
        )


def test_layer_diagnosis():
    net, _ = initialize(873, torch.device("cpu"))
    x = np.ones((16, 5), dtype="<i8") * 10000
    rows = np.array([[0, 16, 0]])
    for old in (True, False):
        v = diagnose(net, SimpleNamespace(tape=x), rows, 512, old)
        assert (
            v["calls"] == 24
            and not v["local_failures"]
            and not v["bad_parameter_count"]
        )
    assert observe_path.get() is None


def test_replay_gates(tmp_path, monkeypatch):
    net = torch.nn.Linear(1, 1)
    opt = {"price": SimpleNamespace(state={0: dict(step=torch.tensor(512))})}
    seen = []

    def update(n, o, d, r, b, k):
        if observe_path.get() is legacy_scores and k == 736:
            raise RuntimeError("non-finite")
        o["price"].state[0]["step"] += 1
        seen.append(k)
        y = incident.REFERENCE.get(k, [1, 1, 1, 1])
        return dict(loss=y[:2], gradient=y[2:], step=k)

    def trace(n, d, r, b, old):
        return dict(
            local_failures=int(old),
            bad_parameter_count=int(old),
            loss=[1, 1],
            address="same",
        )

    monkeypatch.setattr(incident, "update", update)
    monkeypatch.setattr(incident, "diagnose", trace)
    target = tmp_path / "trace.json"
    replay(net, opt, None, list(range(768)), 16384, target, dict(passed=False))
    assert read(target)["passed"] and seen == list(range(513, 769))
    opt["price"].state[0]["step"].fill_(512)
    monkeypatch.setattr(
        incident, "diagnose", lambda *args: trace(None, None, None, None, False)
    )
    with pytest.raises(RuntimeError, match="Cannot attribute"):
        replay(net, opt, None, list(range(768)), 16384, target, dict(passed=False))
    assert not read(target)["passed"]
