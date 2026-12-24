import numpy as np
import torch
from src.market import bounds
from src.net import State, unit
from src.path import Attention, chord, errors, gain, hats, path_mean, render, scale
from src.run import evaluate, models
from src.scenes import bend, stream, walk
from src.slot import calibrate, directional, quote, shortlist, store


def test_all_costs_including_endpoint_errors():
    g = stream(3)
    for n in [3, 4, 17, 512]:
        v = torch.rand(3, n, 4, dtype=torch.float64, generator=g)
        y = torch.rand(3, n, 4, dtype=torch.float64, generator=g)
        w = hats(n, v.dtype)
        torch.testing.assert_close(
            w.square().sum(1) / (n - 1), scale(n, v.dtype).flatten()
        )
        torch.testing.assert_close((w @ v) * 2 / (n - 1), path_mean(v))
        e = errors(v, y)
        for i in {1, n // 2, n - 2}:
            r = render(torch.full((3,), i), v[:, [0, i, -1]], n)
            torch.testing.assert_close(e[:, i - 1], (r - y).square().mean((1, 2)))


def test_market_dp_against_numpy_grid():
    rng = np.random.default_rng(302)
    n = 19
    q = rng.normal(size=(22, n, 4))
    q[0] = 0
    t = np.arange(n)

    def cost(r):
        return ((q - r) ** 2).sum((1, 2))

    line = q[:, 0:1] + t[:, None] / (n - 1) * (q[:, -1:] - q[:, 0:1])
    costs = []
    for k in range(1, n - 1):
        a = q[:, :1] + t[:, None] / k * (q[:, k : k + 1] - q[:, :1])
        b = q[:, k : k + 1] + (t[:, None] - k) / (n - 1 - k) * (
            q[:, -1:] - q[:, k : k + 1]
        )
        costs.append(cost(np.where(t[:, None] <= k, a, b)))
    v = bounds(q)
    assert not v[0].any()
    np.testing.assert_allclose(v[1:, 1], 1 - np.min(costs, 0)[1:] / cost(line)[1:])


def test_family_contains_exact_gain():
    v = walk(stream(90), 8, 32).double()
    m = Attention(True).double()
    with torch.no_grad():
        m.w.zero_()
        m.w[0] = -torch.eye(4)
        m.w[2] = torch.eye(4)
    torch.testing.assert_close(
        m(v) * (v - chord(v)).square().mean((1, 2))[:, None], gain(v, v)
    )


def test_gradient_and_soft_shortcut():
    scores = torch.tensor([[0.0, 0.0]], requires_grad=True)
    p = scores.softmax(1)
    fake = torch.tensor([[-1.0, 1.0]])
    assert (p * fake).sum().square() == 0 and (p * fake.square()).sum() == 1
    e = torch.tensor([[0.5, 2.0]])
    obj = (p * e).sum()
    grad = torch.autograd.grad(obj, scores)[0]
    torch.testing.assert_close(grad, p * (e - obj))


def test_single_wick_should_not_be_the_only_landmark():
    y = torch.zeros(1, 512, 4, dtype=torch.float64)
    y[0, 255, 1] = 1
    g = gain(y, y)
    assert g[0, 254] < 0 and (g == 0).sum() == 509


def test_first_last_and_precision():
    torch.manual_seed(2)
    m = State("P").requires_grad_(False)
    x = walk(stream(3), 32, 32)
    z = m.encode(x)
    w = calibrate(z, x)
    k = torch.arange(32) % 30 + 1
    v = store(z, w, k)
    back, b = shortlist(v, w)
    assert (
        torch.equal(back, k)
        and torch.equal(z[:, :8], v[:, :8])
        and torch.equal(v[:, 256:], z[:, 256:])
    )
    torch.testing.assert_close(quote(v, w), quote(z, w), atol=2e-5, rtol=0)
    q = quote(v, w)
    torch.testing.assert_close(b[:, 1], q[torch.arange(len(v)), k])
    truth = (
        (k[:, None] - torch.arange(1, 32)).sign() * (q[:, 1:, 3] - q[:, 1:, 0])
    ).sum(1)
    torch.testing.assert_close(directional(v, w), truth.double(), atol=2e-5, rtol=0)


def test_counterfactual():
    v, h = bend(stream(99), 6)
    # For a fixed payload sign the address decision must change with the distant background.
    for j in range(0, len(v), 4):
        a, b = h[j], h[j + 2]
        x = v[j : j + 4]
        for k in [a, b]:
            assert torch.equal(
                x[:, k - 3 : k + 4], x[:1, k - 3 : k + 4].expand(4, -1, -1)
            )
        assert torch.equal(x[0].sort(0).values, x[2].sort(0).values)
        assert torch.equal(x[1].sort(0).values, x[3].sort(0).values)
        assert torch.allclose(unit(x), unit(x[:1]).expand(4))
        assert torch.equal(x[:, [0, -1]], x[:1, [0, -1]].expand(4, -1, -1))
    assert (gain(v, v).argmax(1) + 1 - h).abs().max() <= 16


def test_artificial_pipeline():
    m = State("J").requires_grad_(False)
    x = walk(stream(35), 32, 16)
    w = calibrate(m.encode(x), x)
    scores = models(11)
    out = evaluate(m, scores, w, x)
    assert out["n"] == 32 and len(out["results"]) == 6
    b, h = bend(stream(8), 2)
    assert evaluate(m, scores, w, b, pivot=h)["n"] == 8


def test_no_interior_and_unseen_wick():
    from src.run import spike

    m = State("P").requires_grad_(False)
    x = walk(stream(23), 32, 32)
    w = calibrate(m.encode(x), x)
    for n in (1, 2):
        z = m.encode(x[:, :n])
        assert torch.equal(store(z, w, None), z)
    assert len(spike(m, models(11), w)) == 8


def test_full_locked_panel_including_roundoff():
    import hashlib
    from src.identity import CFG

    x, h = bend(stream(CFG["bend_seed"]), CFG["controls"])
    assert (
        hashlib.sha256(x.numpy().tobytes()).hexdigest()
        == "bb1ecf10ea45817fbc48bd87ec6d684f1ca55f2b7e460aeca73773fdb622cb03"
    )
    u = ((h[:, None] - torch.arange(1, 512)).sign() * (x[:, 1:, 3] - x[:, 1:, 0])).sum(
        1
    )
    assert (u.abs() < 0.25).sum() == 12
    m = State("P").requires_grad_(False)
    y = walk(stream(23), 32, 32)
    w = calibrate(m.encode(y), y)
    assert evaluate(m, models(11), w, x, pivot=h)["n"] == 384
