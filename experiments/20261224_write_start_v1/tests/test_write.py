import torch
from src.model import path, Model, D
from src.run import start, baseline
from src.observe import normal, generator, walk, shifts, pair_questions, ordered_raw
from src.tape import N, scale
from src.address import switched

torch.set_num_threads(1)


def test_path_and_derivative():
    for n in (2, 5, 17):
        x = torch.randn((2, 2, n, n), dtype=torch.float64, requires_grad=True)
        i = torch.arange(n)
        d = i[None, :] - i[:, None]
        mask = torch.stack([d > 0, d > 1])
        y = path(x, mask)
        truth = x * 0.0
        for a in range(n):
            for b in range(n):
                j = torch.arange(n)
                k = j[(min(a, b) < j) & (j < max(a, b))]
                if len(k):
                    w = x[..., a, k].softmax(-1)
                    truth[..., a, b] = (
                        w
                        * (
                            x[..., a, k]
                            - x[..., a, b, None]
                            - x[..., k, k]
                            + x[..., k, b]
                        )
                    ).sum(-1)
        torch.testing.assert_close(y, truth, atol=1e-12, rtol=1e-12)
        cot = torch.randn_like(x)
        torch.testing.assert_close(
            torch.autograd.grad(truth, x, cot)[0],
            torch.autograd.grad(y, x, cot)[0],
            rtol=1e-11,
            atol=1e-11,
        )


def test_matched():
    x = torch.tensor([[[0, 2, -1, 1], [0, 4, -1, 1], [0, 2, -8, 1], [0, 1, -2, 1]]])
    i, y = switched(x.numpy())
    assert i.tolist() == [0] and y[0, 3, 1] == 4
    t = pair_questions(16, 5001)
    b = pair_questions(16, 5002)
    assert ordered_raw((t, b))["all_four"] == 0
    assert t[0].shape == (16, 4, N, 4)
    assert (t[1][:, 0, 0] == -t[1][:, 2, 0]).all()
    assert (t[1][:, 1, 1] == -t[1][:, 0, 1]).all()
    assert (t[1][:, 0, 0] == t[1][:, 1, 0]).all()


def test_no_other_difference():
    x = walk(12, generator(148))
    y = shifts(x)
    assert torch.equal(scale(x), scale(y))
    a = baseline(806)
    b = baseline(806)
    assert start(a, x, False) == start(b, x, True)
    for (n, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(p, q) == (not n.startswith("joint.fold."))
    mats = b.joint.matrices()
    z = torch.randn(3, N * 8 - 3)
    torch.testing.assert_close(
        b.joint.pack(b.joint.unpack(z, mats), mats), z, atol=1e-5, rtol=1e-5
    )
    assert all(m.shape == (2 * D, D) for m in mats[1])


def test_batch_isolation():
    m = Model()
    raw = walk(4, generator(127))
    z = m.record(normal(raw), scale(raw))
    t = m.restore(z[:1])
    with torch.no_grad():
        for p in m.encoder.parameters():
            p.zero_()
    assert torch.equal(t, m.restore(z[:1]))
    torch.testing.assert_close(t, m.restore(z)[:1], atol=1e-4, rtol=1e-4)
