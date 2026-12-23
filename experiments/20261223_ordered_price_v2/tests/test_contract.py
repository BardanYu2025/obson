import pytest
import numpy as np
import torch
from src.audit import batch, gradients
from src.model import Edges, encode, read, weights, distortion
from src.paths import general, book
from src.market import risks


@pytest.mark.parametrize("arm", ["order", "bag"])
@pytest.mark.parametrize("n", [1, 8, 9, 40, 512])
def test_price(arm, n):
    torch.manual_seed(8)
    p = general(19, 2, n).float()
    z = encode(Edges(24), p, arm)
    assert z.shape == (2, 4096) and z.dtype == torch.float32
    k, y = read(z.detach().clone())
    assert (
        (k == n).all()
        and torch.equal(p, y[:, :n])
        and torch.count_nonzero(y[:, n:]) == 0
    )
    m = read(z, 0.0)[1][:, :n]
    target = ((p - m) / (p[:, 0:1, 0:1] * 0.0004)).square() / 3
    torch.testing.assert_close(distortion(z)[:, :n], target, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("w", [24, 96, 256])
def test_params(w):
    m = Edges(w)
    # lift 5d, qkv 3d(d+1), rotation d, phrase (3d+1)d,
    # key and query 2d(d+1), value 4(d+1), norm 2d.
    assert sum(p.numel() for p in m.parameters()) == 8 * w * w + 18 * w + 4


@pytest.mark.parametrize("arm", ["order", "bag"])
def test_no_leak(arm):
    torch.manual_seed(99)
    m = Edges(24)
    p, t = batch(3, 871)
    zero, signal = gradients(m, arm, p, t)
    assert zero == 0 and signal > 0
    p = p.requires_grad_()
    value = read(encode(m, p, arm), 0.0)[1][0, t[0]].sum()
    d = torch.autograd.grad(value, p)[0][0]
    assert (d[t[0] - 1 : t[0] + 2] == 0).all()
    assert (d[t[0] + 5 :] == 0).all()
    assert d[1 : t[0] - 1].abs().sum() > 0 and d[t[0] + 2 : t[0] + 5].abs().sum() > 0


def test_order():
    torch.manual_seed(1234)
    logits = torch.randn(5, 11, 11, dtype=torch.float64)
    v = torch.randn(5, 11, 4, dtype=torch.float64)
    w = weights(logits, "order")
    assert (w.triu(1) == 0).all() and (w.sum(2) <= 1).all()
    for i in range(11):
        h = 0.0
        for j in range(i + 1):
            p = logits[:, i, j, None].sigmoid()
            h = p * v[:, j] + (1 - p) * h
        torch.testing.assert_close((w @ v)[:, i], h, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "case,n",
    [("short", 40), ("shift", 80), ("long", 512), ("decoy", 40), ("repeat", 40)],
)
def test_equal_multisets(case, n):
    p, t, a, _ = book(24, 1, n, case)
    assert (t == t[0]).all()
    j = int(t[0])
    assert torch.equal(torch.sign(p[:, j, 3] - p[:, 0, 0]), a.sign().float())

    def triples(i):
        return sorted(
            tuple(x.flatten().tolist()) for x in p[i, : j - 1].unfold(0, 3, 1)
        )

    assert triples(0) == triples(6)
    assert torch.equal(p[0, j + 2 :], p[6, j + 2 :])
    assert a[0] * a[6] < 0
    torch.manual_seed(1453)
    y = read(encode(Edges(24), p, "bag"), 0)[1]
    torch.testing.assert_close(y[0, j], y[6, j], atol=0.002, rtol=0)


def test_invalid():
    with pytest.raises(ValueError):
        read(torch.zeros(1, 4096))
    with pytest.raises(ValueError):
        encode(Edges(24), torch.ones(1, 513, 4), "bag")
    with pytest.raises(ValueError):
        encode(Edges(24), torch.ones(1, 9, 4).double(), "bag")
    with pytest.raises(AssertionError):
        Edges(23)


def test_market_controls():
    x = general(191, 5, 65).numpy()
    old, obs = risks(x)
    y = x.copy()
    y[:, 31:34] *= 1.2
    new, f = risks(y)
    assert not np.allclose(f["close"], obs["close"])
    assert all(np.array_equal(z, new[k]) for k, z in old.items())
    for sign in (-1, 1):
        i = 32 + sign * np.arange(8, 20)
        j = i + sign * 12
        y[:, i], y[:, j] = x[:, j], x[:, i]
    r, _ = risks(y)
    for field in ["close", "span"]:
        for a, b in [
            ("symmetric", "symmetric"),
            ("local", "local"),
            ("reverse", "inner"),
        ]:
            np.testing.assert_allclose(
                r[field + "_" + a], old[field + "_" + b], atol=1e-9, rtol=0
            )


def test_reporting():
    import json
    from src.market import check
    from src.audit import assess

    fake = np.arange(256)
    ids = np.column_stack((fake % 16, fake // 16))
    x = general(834, 256, 65).numpy()
    pred, y = risks(x)
    results = check(ids, {k: (v - y[k.split("_")[0]]) ** 2 for k, v in pred.items()})
    assert json.loads(json.dumps(results, allow_nan=False)) == results
    stub = Edges(24)
    vals = assess(stub, "order", "double", 16, 7712)
    assert json.loads(json.dumps(vals, allow_nan=False)) == vals
    assert vals["graded_n"] > 0
