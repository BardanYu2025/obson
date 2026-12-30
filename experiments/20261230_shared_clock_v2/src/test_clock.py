import numpy as np
import torch
from screen import flip, odd, measurements, quiet
from finite import build, data, worlds, sim


def sample(seed=50, n=96):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(n, 2, 2, 512, 4))
    t.sort(axis=-1)
    return t[..., [1, 3, 0, 2]]


def test_involution():
    x = sample()
    a = x.reshape(-1, 8, 64, 4)
    y = flip(a)
    np.testing.assert_allclose(flip(y), a, atol=1e-12)
    np.testing.assert_allclose(odd(y), -odd(a), atol=1e-12)
    np.testing.assert_allclose(y[..., 0, 0], a[..., 0, 0], atol=1e-12)
    np.testing.assert_allclose(y[..., -1, 3], a[..., -1, 3], atol=1e-12)
    np.testing.assert_allclose(
        (a[..., 1] - a[..., 2]).sum(-1), (y[..., 1] - y[..., 2]).sum(-1)
    )
    np.testing.assert_allclose(
        abs(a[..., 1:, 0] - a[..., :-1, 3]).sum(-1),
        abs(y[..., 1:, 0] - y[..., :-1, 3]).sum(-1),
    )
    assert np.all(y[..., 1] >= y[..., 0]) and np.all(y[..., 2] <= y[..., 3])
    np.testing.assert_array_equal(quiet(y), quiet(a))


def test_swaps():
    x = sample()[:, :, :, :128]
    s, q = measurements(x)
    y = x.copy()
    y[:, 1] = x[:, 1, ::-1]
    t, r = measurements(y)
    np.testing.assert_array_equal(q, r)
    for k in s:
        np.testing.assert_allclose(t[k] + s[k], 1)
    y = x.copy()
    y[:, 0, :, :64] = flip(y[:, 0, :, :64].reshape(-1, 4, 16, 4)).reshape(-1, 2, 64, 4)
    z, r = measurements(y)
    np.testing.assert_array_equal(q, r)
    np.testing.assert_allclose(z["interaction"] + s["interaction"], 1)
    np.testing.assert_allclose(z["last"], s["last"])
    x[:, 1] = x[:, 0]
    assert np.mean(measurements(x)[0]["interaction"]) == 1.0


def test_additive_and_grad():
    torch.manual_seed(7)
    b = torch.randn(5, 2, 2, 1, 32)
    c = torch.randn(5, 2, 2, 1, 32)
    # Equal energy first and second in disjoint subspaces, normalization doesn't mix views.
    u = torch.tensor([1, -1, 1, -1.0]).reshape(1, 1, 1, 4, 1)
    v = torch.tensor([1, 1, -1, -1.0]).reshape(1, 1, 1, 4, 1)
    b[..., 16:] = 0
    c[..., :16] = 0
    h = b * u + c * v
    torch.testing.assert_close(
        sim(h.reshape(-1, 32))[1], torch.zeros(2, 5), atol=1e-7, rtol=0
    )
    f = build()
    s, a = worlds(1, 1, 16)
    z = f[:3](data(s, a))
    k = sim(z)[1]
    k.sum().backward()
    assert all(
        torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in f[:3].parameters()
    )
    assert all(p.grad is None for p in f[3:].parameters())


def test_split():
    for split in (1, -1):
        s, a = worlds(99, split, 256)
        bits = s[..., :4] * s[..., 4:]
        assert (bits.prod(-1) == split).all()
        assert (bits[:, 0] == bits[:, 1]).all()
        assert np.all((bits[:, 0, 0] != bits[:, 0, 1]).any(axis=-1))
        x = data(s, a).numpy().reshape(-1, 4, 8, 8, 4)
        np.testing.assert_allclose(flip(x[:, 0, :4]), x[:, 1, :4], atol=1e-6)
        np.testing.assert_allclose(x[:, 0, 4:], x[:, 1, 4:])


def test_overlapping_contracts(tmp_path):
    import json
    from market import addresses

    records = []
    blocks = []
    for p, c in [
        ("rb", "one"),
        ("rb", "two"),
        ("cu", "one"),
        ("cu", "two"),
        ("IF", "first"),
    ]:
        for day in [1, 15]:
            clock = np.arange(868, 900) + day * 1440
            records.append(
                [p, c if p != "IF" else str(day), 1, "train", 32 * len(records), 32]
            )
            blocks.append(clock)
    (tmp_path / "runs.json").write_text(json.dumps(records))
    rows = addresses(tmp_path, np.concatenate(blocks)[:, None], 32)
    assert len(rows) == len(set(rows)) == 4
    assert all(
        r[1:3] == ("cu", "rb") and r[4] - r[3] == 32 and r[6] - r[5] == 32 for r in rows
    )
