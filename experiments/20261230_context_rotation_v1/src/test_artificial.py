import torch

from artificial import sample, score, qr, step, mapping, DT


def test_bound():
    x = (
        torch.tensor(
            [
                [
                    [[1, 1, 0, 0, 0], [1, -1, 0, 0, 0]],
                    [[-1, -1, 0, 0, 0], [-1, 1, 0, 0, 0]],
                ]
            ],
            dtype=torch.float32,
        )
        / 2**0.5
    )
    w = torch.eye(5, dtype=DT)
    assert score(mapping(x, w, "original")).item() < 0
    assert score(mapping(x, w, "cayley")).item() > 0


def test_reverse():
    g = torch.Generator().manual_seed(7)
    frame = qr(torch.randn(12, 5, generator=g, dtype=DT))
    x, y = sample(g, frame, 5, "triangle", 0.25)
    assert (torch.prod(y, -1) == -1).all()
    for kind in ["original", "cayley", "shuffled"]:
        z = mapping(x, frame, kind)
        assert torch.allclose(mapping(z, frame, kind, True), x, atol=1e-6)
        assert torch.allclose(x.norm(dim=-1), z.norm(dim=-1))
    assert (y * score(mapping(x, frame, "cayley")) > 0).all()


def test_shuffle():
    g = torch.Generator().manual_seed(9)
    frame = qr(torch.randn(14, 5, generator=g, dtype=DT))
    x, y = sample(g, frame, 19, "train", 0.25)
    assert torch.equal(
        step(x, y.roll(1, 0), frame, "cayley"), step(x, y, frame, "shuffled")
    )
    assert not torch.equal(step(x, y, frame, "cayley"), step(x, y, frame, "shuffled"))


def test_gradient():
    g = torch.Generator().manual_seed(10)
    frame = qr(torch.randn(16, 5, generator=g, dtype=DT))
    x, y = sample(g, frame, 8, "train", 0.25)
    w = qr(torch.randn(16, 5, generator=g, dtype=DT)).requires_grad_()
    d = torch.randn(w.shape, dtype=w.dtype, generator=g)
    d = d / d.norm()
    (grad,) = torch.autograd.grad(step(x, y, qr(w), "cayley"), w)
    eps = 0.002
    actual = (
        step(x, y, qr(w + eps * d), "cayley") - step(x, y, qr(w - eps * d), "cayley")
    ) / (2 * eps)
    assert torch.allclose(actual, (grad * d).sum(), atol=2e-5)
