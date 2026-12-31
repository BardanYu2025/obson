import torch
from model import CONTENT
from network import Screen
from progressive import span, fourth, Record, pack, unpack, ARMS, objective, WIDTHS

torch.set_num_threads(1)


def test_loss():
    torch.manual_seed(4)
    x = torch.randn(9, 32, dtype=torch.double)
    u = torch.nn.functional.pad(x, (1, 0))
    d = u[:, None] - u[:, :, None]
    torch.testing.assert_close(fourth(x), d.pow(4).mean((1, 2)).pow(0.25))
    torch.testing.assert_close(span(u), d.abs().amax((1, 2)))


def test_prefix():
    a = torch.arange(256).byte()
    assert torch.equal(
        unpack(pack(unpack(a[:, None]))).flatten(), unpack(a[:, None]).flatten()
    )
    x = torch.randn(320, CONTENT)
    for k in ARMS:
        m = Record(x, k)
        m.skew.data.normal_(0, 0.025)
        o = m.maps()
        y = m.progressive(x, o)
        code = m.first(x, o)
        w, v = m.full_maps(o)
        torch.testing.assert_close(
            w @ v, torch.eye(CONTENT, dtype=torch.double), atol=2e-6, rtol=2e-6
        )
        for n, part in zip(WIDTHS, y.chunk(3)):
            torch.testing.assert_close(part, m.preview(code[:, : n // 2], o))
            z = m.mu.double() + (x - m.mu).double() @ w @ v
            torch.testing.assert_close(x, z.float(), atol=4e-6, rtol=4e-6)


def test_update():
    net = Screen().requires_grad_(False)
    x = torch.randn(150, 32, 4)
    for k in ARMS:
        bank = torch.randn(150, CONTENT) if k != "R" else x.flatten(1)
        m = Record(bank, k)
        loss = objective(net, m, bank[:7], x[:7], net.joint.matrices())
        loss.backward()
        for name, p in m.named_parameters():
            if k == "T" and name == "skew":
                assert p.grad is None
            else:
                assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
        assert all(p.grad is None for p in net.parameters())


def test_questions_and_bound():
    from evaluate import measure, paired, change

    q = paired(12, 21)
    torch.testing.assert_close(q[:, 2, 16:], q[:, 3, 16:])
    torch.testing.assert_close(q[:, 2, :8], q[:, 3, 8:16])
    assert change(q.flatten(0, 1).flatten(1))["ties"] == 0
    y = torch.randn(8, 32)
    assert measure(y, y, y)["coverage"] == 1
    assert measure(y, y, torch.zeros_like(y))["coverage"] == 0


def test_every_route(tmp_path, monkeypatch):
    import trial
    from base import read

    monkeypatch.setattr(
        trial, "restore", lambda path, seed: Screen().requires_grad_(False)
    )
    monkeypatch.setattr(trial, "sha", lambda path: "test-only")
    for k in ARMS:
        trial.main(tmp_path, tmp_path / k, 873, k, steps=1, smoke=True)
        r = read(tmp_path / k)
        assert r["smoke"] and r["trace"]["1"]["full_error"] < 0.0001


def test_unrounded_equality():
    from evaluate import measure, simple
    from paths import tape, raw

    f = torch.tensor([[-1.544118046760559, -0.1624005138874054] * 16])
    z = torch.full_like(f, -0.8000001311302185)
    assert measure(f, f, z)["coverage"] == 0
    c = raw(tape(512, 460001))
    for v in simple(raw(tape(2048, 460000)), c).values():
        measure(c[..., 3], c[..., 3], v)
