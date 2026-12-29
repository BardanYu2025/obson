import torch, numpy as np
from pairs import prompts, coordinates, facts, objective, orient, reverse_path
from geometry import contrast, shape, TRAIN
from artificial import walk, Axis
from screen import options


def test_symmetry():
    q = walk(80, 33)
    assert torch.equal(q, reverse_path(reverse_path(q)))
    for n in TRAIN:
        for k in [0, 1]:
            t = prompts(q, n, k)
            assert torch.equal(t[:, 0], q)
            assert contrast(t.flatten(2)).abs().max() == 0
            g = (t[:, :, 1:, 0] - t[:, :, :-1, 3]).abs().sort(-1).values
            assert torch.equal(g, g[:, :1].expand_as(g))
            for h, kind in enumerate(["bow", "extrema"]):
                y = shape(t.flatten(0, 1), n, kind).prod(-1).reshape(-1, 4)
                torch.testing.assert_close(
                    y,
                    y[:, :1]
                    * (torch.tensor([[1, -1, -1, 1]]) if k == h else torch.ones(1, 4)),
                )
                z = coordinates(t.flatten(0, 1).double(), n, h).view(len(q), 4, 2, -1)
                if k == h:
                    torch.testing.assert_close(z[:, 0, 0], -z[:, 2, 0])
                    torch.testing.assert_close(z[:, 0, 1], -z[:, 1, 1])
                else:
                    torch.testing.assert_close(z, z[:, :1].expand_as(z))


def test_identity():
    x = coordinates(walk(8, 4), 16, True)
    p = (x[:, 0, :, None] * x[:, 1, None, :]).flatten(1)
    torch.testing.assert_close(facts(x, x), p @ p.T)
    q = torch.randn(8, 4, 6, dtype=torch.double, requires_grad=True)
    y = torch.randn(8, 6, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: objective(a, b, facts(x, x).double(), "joint"), (q, y)
    )


def test_options():
    class Fake:
        def encode(self, q):
            r = q.flatten(1)
            return torch.cat(
                [
                    r[:, :3],
                    torch.nn.functional.pad(r, (0, 125)),
                    torch.nn.functional.pad(r, (0, 125)),
                ],
                1,
            )

    r = options(walk(96, 123), Fake(), 12, {"joint": (False, None)})
    for k in ["extrema", "bow"]:
        assert np.nanmean(r[k + "_joint"]) == 0.5
