from src.run import examples, analytic, witness, C
import torch


def test_pair():
    x, y = examples()
    assert torch.equal(x[:, C - 8 : C + 9], y[:, C - 8 : C + 9])
    assert (analytic(x) > analytic(y)).all()


def test_background():
    torch.set_num_threads(2)
    m = witness()
    with torch.no_grad():
        x = torch.randn(2, 512, 4, dtype=torch.double)
        torch.testing.assert_close(analytic(x), m(x)[:, C, 4], atol=1.0e-10, rtol=0)
