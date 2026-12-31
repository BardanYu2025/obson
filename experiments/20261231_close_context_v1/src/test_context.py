import torch
from paths import raw, tape
from model import D
from network import Screen
from measure import role, change, distances, kernel_read, price_stats
from trial import forward

torch.set_num_threads(1)


def test_distance_needs_joint_term():
    c = torch.zeros(4, 32, 4)
    c[:, 2, 3] = torch.tensor([-1.0, -1.0, 1.0, 1.0])
    c[:, -1, 3] = torch.tensor([-1.0, 1.0, -1.0, 1.0])
    r = distances(c)[:, 2]
    assert r.tolist() == [0.0, 2.0, 2.0, 0.0] and r[0] - r[1] - r[2] + r[3] == -4
    signed = c[:, 2, 3] - c[:, -1, 3]
    assert signed[0] - signed[1] - signed[2] + signed[3] == 0


def test_edit():
    q = tape(40, 21)
    b = change(q)
    assert torch.equal(b[:, 16:], q[:, 16:])
    assert torch.equal(q[:, 1:, 0] - q[:, :-1, 3], b[:, 1:, 0] - b[:, :-1, 3])
    assert torch.equal((q[:, :16] - q[:, :16, :1]).flip(1), b[:, :16] - b[:, :16, :1])
    assert torch.equal(change(b), q)
    assert torch.equal(role(q), role(raw(q)))


def test_role():
    q = torch.full((1, 32, 4), 10.0)
    q[:, :16, 1] = 15
    q[:, 16:31] = 1
    assert role(q).item() == 1.0
    q[:, -1, 3] = 1
    assert role(q).item() == -1.0


def test_kernel_no_dependence():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(16, 6, generator=g, dtype=torch.double)
    for order in (1, 2):
        a = kernel_read(x[:10], x[:10, 3], x[10:], order)
        b = kernel_read(x[:10], x[:10, 3], x[10:12], order)
        torch.testing.assert_close(a[:2], b)


def test_stop_on_control():
    torch.manual_seed(71)
    net = Screen()
    head = torch.nn.Linear(D, 1, bias=False)
    x = raw(tape(4, 31))
    reference = net(x)[0]
    for k in ("I", "O", "P"):
        net.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        p, i, o, y = forward(net, head, x, k)
        torch.testing.assert_close(y, reference)
        (o if k == "O" else i).backward()
        assert head.weight.grad.norm() > 0
        assert (net.start[0].weight.grad is None) == (k == "P")
        assert all(a.grad is None for a in net.groups()[1])


def test_algebra():
    x = raw(tape(48, 3))
    a = price_stats(x, x)
    assert (
        a["mae"] == a["old"] == a["recent"] == a["false_turn"] == a["wick"] == 0
        and a["turn_recall"] == 1
    )
    net = Screen()
    z = torch.randn(20, 253)
    b = torch.randn_like(z)
    m = net.joint.matrices()
    expand = lambda x: net.joint.unpack(x, m)
    torch.testing.assert_close(
        expand(z + b), expand(z) + expand(b), atol=3e-6, rtol=1e-5
    )


def test_inference_shapes_and_determinism():
    from measure import evaluate

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(524)
    # Disposable untrained model, disjoint synthetic input, no result saved.
    from unittest.mock import patch
    from measure import material

    q, _ = material()
    q = q.roll(3, 1)
    with patch("measure.material", return_value=(q, role(q))):
        stats = evaluate(Screen(), torch.nn.Linear(D, 1, bias=False), "P")
    assert len(stats["transfer"]["512-2"]["per_chart"]) == 1024
