import torch
import numpy as np
import pytest
from src.candles import C, twins, batch, facts, blind, inputs
from src.training import (
    generator,
    model,
    scales,
    structural,
    predict,
    objective,
    checksum,
    overlap,
)
from src.model import Codec, pack, unpack, read, store
from src.transfer import segments, pair, headless
from src.price import evaluate, metrics
from src.decision import table, compare

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def test_bytes():
    bits = torch.arange(256).byte()
    assert torch.equal(pack(unpack(bits)), bits)
    u = torch.linspace(-1, 1, 512 * 4).view(1, 512, 4).requires_grad_(True)
    z = store(u, "byte")
    assert torch.equal(unpack(pack(u)), z) and pack(u).nbytes == 512
    z.sum().backward()
    assert torch.equal(u.grad, torch.ones_like(u))


def test_addresses():
    x = torch.randn(3, 512, 4)
    a = torch.tensor([[1, 37], [4, 91], [19, 11]])
    n = 47
    oracle = torch.stack(
        [
            torch.stack(
                [
                    torch.cat(
                        [
                            seq[start + i * n // 8 : start + (i + 1) * n // 8].mean(0)
                            for i in range(8)
                        ]
                    )
                    for start in v
                ]
            )
            for seq, v in zip(x, a)
        ]
    )
    torch.testing.assert_close(read(x, a, n), oracle)
    assert torch.equal(pair(x, a, n), -pair(x, a.flip(1), n))
    with pytest.raises(ValueError):
        read(x, a, 512)


def test_facts():
    x = torch.zeros(1, 6, 4)
    x[0, :, 3] = torch.tensor([2, 1, 0, -1, 3, -2])
    torch.testing.assert_close(
        facts(x), torch.tensor([[5.0, 4.0, 0.5, 2 / 6, 2 / 6, 2 / 6, 2 / 6, 1 / 6]])
    )


def test_twins_and_change_of_anchor():
    for n in C["test_lengths"]:
        x, a = twins(generator(n), 32, n)
        y, v = segments(x[:, 1:], a, n)
        y2, v2 = segments(x[:, :512], a + 1, n)
        assert torch.equal(y, y2) and torch.equal(v, v2)
        assert (x[:, :, 1] >= x[:, :, [0, 3]].amax(2)).all()
        assert (x[:, :, 2] <= x[:, :, [0, 3]].amin(2)).all()
        assert (y > 0).any(0).all() and (y < 0).any(0).all()
    b = batch(generator(100), 2)
    torch.testing.assert_close(
        overlap(b["old"], b["now"], b["offset"]),
        torch.zeros_like(b["old"][:, 1:]),
        atol=2e-5,
        rtol=1e-6,
    )
    assert (b["old"][:, 0, 0] == 0).all() and (b["now"][:, 0, 0] == 0).all()


def test_blindness():
    b = batch(generator(123), 5)
    n = b["n"]
    m = b["masked"]
    x = b["now"].clone()
    x[m[:, :, 4] == 0] += torch.randn_like(x)[m[:, :, 4] == 0]
    a, c, _ = blind(x, b["pair"], n, 5, b["sign"] < 0)
    assert torch.equal(a, m) and not torch.equal(c, b["card"])
    x = b["now"].clone()
    x[m[:, :, 4] == 1] += 1
    _, c, _ = blind(x, b["pair"], n, 5, b["sign"] < 0)
    assert torch.equal(c, b["card"])
    net = model(3)
    z = net.writer(m, 30.0)
    torch.testing.assert_close(
        net.margin(z, b), -net.margin(z, {**b, "card": b["card"].flip(1)})
    )


def test_crossfit():
    x = torch.randn(6, 3, 4, dtype=torch.double, requires_grad=True)
    y = torch.randn(6, 3, 2, dtype=torch.double)
    a, b = x.flatten(0, 1).chunk(2)
    u, v = y.flatten(0, 1).chunk(2)
    hope = (
        (predict(a, u, b) - v).square().mean() + (predict(b, v, a) - u).square().mean()
    ) / 2
    torch.testing.assert_close(hope, structural(x, y, "cross"))
    assert torch.autograd.gradcheck(lambda e: structural(e, y, "cross"), (x,))
    assert structural(x, y, "self") < hope


@pytest.mark.parametrize("kind", ["byte", "float"])
def test_losses(kind):
    s, v = scales()
    m = model(9)
    assert checksum(m.state_dict()) == checksum(model(9).state_dict())
    x = objective(m, v[0], s, kind, "self")
    y = objective(m, v[0], s, kind, "cross")
    assert torch.equal(x[1], y[1])
    assert x[0][0] == y[0][0] and x[0][1] != y[0][1] and x[0][2] == y[0][2]
    for loss in y[0]:
        grad = torch.autograd.grad(loss, m.writer.embed[0].weight, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
    sum(y[0]).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())


def test_full_shape():
    m = Codec(w=128, local=96, h=4, d=6)
    z = m.writer(inputs(torch.randn(2, 512, 4)), 30.0)
    assert z.shape == (2, 512, 4)
    p = m.price(store(z, "byte"), 30.0)
    p.mean().backward()
    assert (p[:, :, 1] >= p[:, :, [0, 3]].amax(2)).all()
    assert (p[:, :, 2] <= p[:, :, [0, 3]].amin(2)).all()


def test_decision(monkeypatch):
    s, _ = scales()
    for key in ("bank", "evaluation", "price_n"):
        monkeypatch.setitem(C, key, 64)
    m = model(33).eval()
    with torch.inference_mode():
        rows, _ = headless(m, s)
        scores = evaluate(m, s)
    rows.update({"init_" + k: v for k, v in rows.items()})
    t = table(rows)
    assert not compare(t, t, scores, scores, "byte")["passed"]
    x = batch(generator(94), 1)["now"]
    answer = metrics(x, x)
    assert answer["peak_recall"] == answer["trough_precision"] == 1
    assert answer["false"] == answer["ohlc"] == 0
    assert np.isfinite(scores["entropy"])
