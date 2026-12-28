import torch
from audit import regress, COUNTS, WIDTH
from writer import position, assignment


def test_fit_and_ties():
    torch.manual_seed(500)
    x = torch.randn(12, 5, dtype=torch.double)
    y = torch.randn(12, 3, dtype=torch.double)
    p, f, w, _ = regress(x, y, x, 0.001)
    torch.testing.assert_close(p, f)
    torch.testing.assert_close(x.T @ (f - y) / len(x) + 0.001 * w, torch.zeros_like(w))
    q = torch.tensor([[1, 2, 2, 4]], dtype=torch.double)
    r, d = position(q, q)
    delta = q[:, :, None] - q[:, None, :]
    torch.testing.assert_close(r, delta.sign().mean(2))
    torch.testing.assert_close(d, delta.abs().mean(2))
    assert sum(WIDTH) == 448 and COUNTS[0] > COUNTS[1] > 253
    assert not (
        assignment(COUNTS[0], 1811, "shuffled") == torch.arange(COUNTS[0])
    ).any()
