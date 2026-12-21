import numpy as np
import pytest
import torch
from src.artificial import clean, tape, select
from src.data import prices
from src.lattice import rounded, pack, unpack, decode, encode, limits
from src.check import apply

from src.codec import Model, box, circle


def test_exact_all_signed_values():
    q = np.arange(-2048, 2048).reshape(2, 512, 4)
    assert np.array_equal(unpack(pack(q)), q)
    assert pack(q).nbytes == 6144
    with pytest.raises(OverflowError):
        pack(q + 1)
    with pytest.raises(OverflowError):
        rounded(np.array([1.0e8]))


def test_hidden_quotes_endpoints_and_anchor():
    x = clean(tape(6, 412)[:, :512])
    v = prices(x)
    mask = select(6, 140).numpy()
    other = np.where(mask[..., None], v, 1e12)
    assert np.array_equal(encode(v, mask), encode(other, mask))
    assert np.array_equal(encode(v), encode(v + 120))
    # Changing a previous observed block must not redirect the later reset.
    h = np.ones_like(mask)
    h[:, 8:16] = False
    earlier = v.copy()
    earlier[:, :8] += 10.0
    assert np.array_equal(encode(v, h)[:, 16:], encode(earlier, h)[:, 16:])


def test_quote_error_bound():
    x = clean(tape(5, 777)[:, :512])
    p = prices(x)
    p[:, 160:] += 200
    p[:, 312:] -= 3000
    q = encode(p)
    a = decode(unpack(pack(q)), p[:, 0, 0])
    assert (np.abs(a - p) <= limits(q) + 1e-9).all()
    assert np.all(a[:, :, 1] >= np.maximum(a[:, :, 0], a[:, :, 3]))
    assert np.array_equal(encode(np.zeros_like(p)), np.zeros_like(q))


@pytest.mark.parametrize("w", [16, 64, 256])
def test_context(w):
    a = torch.randint(-500, 501, (2, 512, 3)).float() / 128
    y = torch.nn.functional.avg_pool1d(
        torch.nn.functional.pad(a.transpose(1, 2), (w // 2, w // 2 - 1)), w, 1
    ).transpose(1, 2)
    torch.testing.assert_close(box(a, w), y, atol=0, rtol=0)


def test_integer_lifts_with_extreme_codes():
    torch.manual_seed(932)
    net = Model()
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0, 0.9)
        q = torch.randint(-2048, 2048, (19, 512, 4)).float()
        z = torch.from_numpy(apply(net, q.numpy(), True)).float().flatten(1)
        assert z.shape == (19, 2048) and not torch.equal(z, q.flatten(1))
        assert torch.equal(net(q[:1]), z[:1])
        assert torch.equal(net.recover(z[:1]), q[:1])
        assert torch.equal(circle(q + 4096), q)
