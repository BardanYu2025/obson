import numpy as np
import torch
from src.market import support
from src.net import State, unit
from src.scenes import quartet, stream, walk
from src.study import models
from src.write import (
    answers,
    binary,
    calibrate,
    decode,
    indices,
    quote,
    span,
    summarize,
    write,
)


def test_span_matches_enumeration_and_joint_information():
    for n in (1, 2, 3, 7):
        p = torch.rand(2, n, n, dtype=torch.float64)
        p /= p.sum((1, 2), keepdim=True)
        v = span(p)
        expected = torch.zeros_like(v)
        for i in range(n):
            for j in range(n):
                expected[:, min(i, j) + 1 : max(i, j), int(j < i)] += p[:, i, j, None]
        torch.testing.assert_close(v, expected)
    # Same two marginals. One case crosses centre both ways; the other does not.
    p = torch.zeros(2, 7, 7)
    p[0, 0, 1] = p[0, 6, 5] = p[1, 0, 5] = p[1, 6, 1] = 0.5
    for d in (1, 2):
        assert torch.equal(p[0].sum(d - 1), p[1].sum(d - 1))
    assert span(p)[:, 3].tolist() == [[0.0, 0.0], [0.5, 0.5]]


def test_null_and_first():
    torch.manual_seed(2)
    m = State("P")
    x = walk(stream(34), 50, 10)
    with torch.no_grad():
        w = calibrate(m.encode(x), x)
        for n in (1, 2, 10):
            z = m.encode(x[:, :n])
            v = write(z, w, torch.randn(len(z), n - 1, 2))
            assert torch.equal(v[:, :8], z[:, :8]) and torch.equal(
                v[:, 8 * n :], z[:, 8 * n :]
            )
            torch.testing.assert_close(quote(z, w), quote(v, w), atol=1e-5, rtol=0.0)
            torch.testing.assert_close(decode(z, w), decode(v, w), atol=1e-4, rtol=0.0)
            if n > 1:
                assert not torch.equal(summarize(z), summarize(v))


def test_quartets():
    u = quartet(stream(100), 9)
    assert (unit(u).reshape(-1, 4).std(1) == 0).all()
    assert torch.equal(
        answers(u[:, 1:])[:, 1].sign(), torch.tensor([1.0, -1.0, -1.0, 1.0]).repeat(9)
    )
    for block in u.split(4):
        for v in block:
            assert sorted(block[0].tolist()) == sorted(v.tolist())
            assert torch.equal(block[0, [0, -1]], v[[0, -1]])
        assert torch.equal(block[0] + block[3], block[1] + block[2])


def test_singleton_and_ties():
    x = np.zeros((3, 6, 4))
    x[0, [1, 2], 1] = 5
    x[0, 5, 2] = -5
    x[1, 2, 1] = 3
    x[1, [1, 5], 2] = -3
    x[2, 1, 1] = 3
    x[2, 2, 2] = -2
    assert support(x).astype(int).tolist() == [
        [1, 0, 1, 1, 0, 0],
        [1, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 0, 0],
    ]


def test_same_logits_at_init_and_path_grad():
    ms = models(3)
    r = torch.randn(2, 8, 8)
    c = torch.randn(2, 8)
    a = ms["A"](r, c)
    b = ms["R"](r, c)
    assert a.shape == b.shape == (2, 8, 8)
    assert torch.equal(b, ms["I"](r, c))
    torch.testing.assert_close(a, a.sum(1)[:, None, :] * a.sum(2)[:, :, None])
    b[:, 0, 1].sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in ms["R"].parameters())
    assert not any(p.requires_grad for p in ms["I"].parameters())


def test_singular_pair():
    y = walk(stream(912), 5, 64)
    i, j = indices(y)
    p = torch.zeros(5, 64, 64)
    p[torch.arange(5), i, j] = 1
    assert torch.equal(span(p), binary(y))


def test_real_tie_interval_vs_brute():
    from src.market import spread

    rng = np.random.default_rng(24)
    x = rng.integers(100, 105, (100, 13, 4))
    x[:, :, 1] = x.max(2) + 1
    x[:, :, 2] = x.min(2) - 1
    x[0] = 111
    mn, mx = spread(x)
    for bar, low, high in zip(x[:, 1:], mn, mx):
        a = np.where(bar[:, 1] == max(bar[:, 1]))[0]
        b = np.where(bar[:, 2] == min(bar[:, 2]))[0]
        v = 1e4 * np.log(bar[:, 3] / bar[:, 0])
        possible = [
            np.sign(j - i) * v[min(i, j) + 1 : max(i, j)].sum() for i in a for j in b
        ]
        np.testing.assert_allclose(
            [low, high], [min(possible), max(possible)], atol=1e-8
        )


def test_end_to_end_smoke():
    from src.study import make, observe, probes, testset as evaluate_test

    torch.manual_seed(81)
    m = State("J").eval().requires_grad_(False)
    x = walk(stream(3), 36, 16)
    w = calibrate(m.encode(x), x)
    ms = models(5)
    with torch.no_grad():
        f, y, _, _ = observe(m, w, ms, x)
        ask = probes(f, y)
        results = evaluate_test(m, w, ms, walk(stream(40), 8, 16), ask)
        assert results["n"] == 8
        for n in (1, 2, 3):
            z = m.encode(x[:, :n])
            assert all(torch.equal(z, r) for _, r in make(z, w, ms))
