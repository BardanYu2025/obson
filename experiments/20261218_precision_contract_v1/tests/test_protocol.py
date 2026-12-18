import numpy as np
import pytest
import torch
from src.artificial import clean, tape, select
from src.screen import code, prices, storage, profile
from src.lattice import rounded, pack, unpack, decode, encode, limits
from src.market import features, study, questions
from src.reference import encode_basis, bars
from src.codec import Model, box, circle, tasks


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
    assert (features(a)[:, :, 2:] >= 0).all()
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
        z = storage(net, q)
        assert z.shape == (19, 2048) and not torch.equal(z, q.flatten(1))
        assert torch.equal(net(q[:1]), z[:1])
        assert torch.equal(net.recover(z[:1]), q[:1])
        assert torch.equal(circle(q + 4096), q)


def test_price_tasks_train_shared_write():
    t = tape(4, 777)
    x, prev = clean(t[:, 1:513]), clean(t[:, :512])
    m = select(4, 91)
    q = code(torch.cat([x, prev, x, x]), torch.cat([torch.ones_like(m)] * 2 + [m, ~m]))
    net = Model()
    for sep in [False, True]:
        grad = profile(net, (q, x, prev, m), sep, torch.ones(4))
        assert min(grad["norm"]) > 0
        a = tasks(net, q, x, prev, m, sep)
        assert a.shape == (4,) and torch.isfinite(a).all()


def test_market_bridge():
    p = np.exp(prices(tape(12, 813)) / 1e4) * 1000
    old = encode_basis(bars(p[:, :512])[1], "conditional")
    stats, fields, extrema = study(p, old)
    assert stats.shape == (12, 12)
    assert fields.shape == (12, 13) and extrema[1] < 2048
    score = questions(p[:, :512])
    assert score.shape == (4, 5) and np.isfinite(score).all()
