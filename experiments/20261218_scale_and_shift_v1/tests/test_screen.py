import numpy as np
import torch
from src.arithmetic import as_half
from src.check import SHIFTS, assess, dataset, fscore, retrieval, signal, via
from src.core import TRACE, Memory, basis, bounded, contexts, crop, legacy, visible
from src.run import WEIGHT, batch, gradients

torch.set_num_threads(1)


def test_frame_all_modes():
    H = torch.eye(512, dtype=torch.float64)
    for k in [2, 4, 8, 16, 32, 64, 128, 256, 512]:
        W = torch.eye(512, dtype=torch.float64).unfold(0, k, 1).mean(-1)
        H += W.T @ W / 9
    spec = torch.linalg.eigvalsh(H / TRACE)
    assert spec.min() >= 1 / TRACE - 1.0e-12 and spec.max() <= 2 / TRACE
    assert abs(spec.sum() - 512) < 1e-8
    x = torch.randn((9, 512), dtype=torch.float64)
    torch.testing.assert_close(bounded(x), (x @ H * x).mean() / (2 * TRACE))
    x = torch.zeros((1, 512), dtype=torch.float64)
    x[:, 94:96] = torch.tensor([0.5, -0.5])
    y = torch.ones_like(x) / 32
    y[:, 256:] *= -1
    torch.testing.assert_close(legacy(x) * 256, legacy(y))
    assert 1 <= bounded(y) / bounded(x) <= 2


def test_shift_interior_and_boundary():
    x = torch.randn((3, 513, 5), dtype=torch.float64)
    base = contexts(x[:, :512], True)
    other = contexts(x[:, 1:], True)
    torch.testing.assert_close(base[:, 32:481], other[:, 31:480])
    assert not torch.allclose(
        contexts(x[:, :512], False)[:, 32:481], contexts(x[:, 1:], False)[:, 31:480]
    )
    for i in (0, 2, 98, 511):
        ref = []
        for k in (1, 4, 16):
            a = torch.nn.functional.pad(x[:, :512], (0, 0, 2 * k - 1, 2 * k - 1))
            bag = torch.stack(
                [
                    a[:, i + j : i + j + 2 * k].reshape(3, 2, k, 5).mean(2)
                    for j in range(2 * k)
                ]
            )
            ref.append(bag.mean(0).flatten(1))
        torch.testing.assert_close(base[:, i, 5:], torch.cat(ref, 1))


def test_basis_and_input_identity():
    torch.testing.assert_close(basis().T @ basis(), torch.eye(64, dtype=torch.float64))
    x = torch.randn(1, 512, 4)
    mask = torch.ones(1, 512, dtype=torch.bool)
    mask[:, 31:37] = False
    z = x.clone()
    z[:, 31:37] = 31
    z[:, 37, 0] = 100
    z[:, 0, 0] = 200
    assert torch.equal(visible(x, mask), visible(z, mask))
    z[:, 37, 1] += 4
    assert not torch.equal(visible(x, mask), visible(z, mask))
    assert crop(x)[0, 0, 0] == 0


def test_math_control():
    one, grid, twins, pos, _, _ = dataset()
    r, v = signal(one).unbind(-1)
    out, raw = assess(one, r, v, signal(grid)[..., 0], signal(twins)[..., 0], pos)
    assert out["stable"] == out["direction"] == out["amplitude"] == 1
    assert out["four"] == len(one)
    zeros = np.zeros_like(raw["stable"])
    assert fscore(zeros) == 0
    assert out["mismatch"] < 0.5
    assert len(SHIFTS) == 14
    assert np.all(retrieval(torch.zeros(768 * 9, 2)) == 0.125)


def test_synthetic_step():
    for roll in (False, True):
        torch.manual_seed(4)
        model = Memory(12)
        inputs = batch(np.random.default_rng(86), 3)
        for frame in (False, True):
            terms = model.objective(*inputs, roll, frame)
            norms = gradients(terms, model)
            assert min(norms[:7]) > 0 and norms[7] == 0
            model.zero_grad()
            (terms @ terms.new_tensor(WEIGHT)).backward()
            assert all(
                q.grad is not None and torch.isfinite(q.grad).all()
                for q in model.parameters()
            )
        with torch.no_grad():
            z = model.encode(crop(inputs[0][:, :512]), inputs[2], roll)
            assert torch.equal(via(z), z)
            np.testing.assert_equal(as_half(z.numpy()), z.numpy())
            assert model.read(via(z))[0].shape == (3, 512, 4)
