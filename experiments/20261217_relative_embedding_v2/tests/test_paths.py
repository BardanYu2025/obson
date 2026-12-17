"""Synthetic tensors only. No actual market samples or weights."""

import inspect
import numpy as np
import pytest
import torch

from src.relative import relative, restore
from src.model import Encoder, PriceProbe, log_quotes
from src.signals import Signals

torch.set_num_threads(2)


def sample(batch=2, n=512):
    rng = np.random.default_rng(512)
    o = 1000.0 + np.cumsum(rng.integers(-5, 6, (batch, n)), axis=1)
    c = o + rng.integers(-2, 3, o.shape)
    h = np.maximum(o, c) + rng.integers(0, 6, o.shape)
    low = np.minimum(o, c) - rng.integers(0, 6, o.shape)
    return np.stack([o, h, low, c], -1)


def x(p):
    return torch.from_numpy(relative(p))


def test_inverse_and_scale():
    p = sample()
    fields = relative(p)
    assert not fields[:, 0, 0].any()
    np.testing.assert_array_equal(relative(p * 2), fields)
    np.testing.assert_allclose(restore(fields, p[:, 0, 0]), p, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(
        np.rint(restore(fields.astype("f4"), p[:, 0, 0]) * 1e4), p * 1e4
    )
    torch.testing.assert_close(
        log_quotes(torch.from_numpy(fields)),
        torch.from_numpy(np.log(p / p[:, :1, :1]) * 1e4),
        rtol=0,
        atol=1e-9,
    )


def test_distinguish_tall_wick_gap_open_and_large_body():
    p = np.array(
        [[[100, 100, 100, 100], [101, h, 100, 102]] for h in [105, 107, 110, 120]],
        dtype=float,
    )
    assert len(np.unique(x(p)[:, 1, 2].numpy())) == 4
    p[:, 1, 1] = 120
    p[0, 1, 0] = 100
    p[2, 1, 3] = 118
    p[3, 1, 3] = 119
    assert len(torch.unique(x(p)[:, 1], dim=0)) == 4


def test_bad_ohlc():
    for quote in ([0, 1, 1, 1], [1, np.nan, 1, 1], [1, 1, 1, 2], [1, 2, 2, 2]):
        with pytest.raises(ValueError):
            relative([[quote]])


def test_shift_requires_new_reference():
    p = sample(1, 513)
    with pytest.raises(ValueError):
        relative(p)
    now = x(p[:, 1:])
    assert not now[:, 0, 0].any()
    p[:, 0] *= 2
    torch.testing.assert_close(x(p[:, 1:]), now, rtol=0, atol=0)
    early = x(p[:, :-1])
    p[:, -1] *= 2
    torch.testing.assert_close(x(p[:, :-1]), early, rtol=0, atol=0)


def test_clean_read_after_discarding_market_and_encoder(tmp_path):
    torch.manual_seed(42)
    enc = Encoder().eval()
    price = PriceProbe().eval()
    p = sample()
    with torch.no_grad():
        z = enc(x(p))
        assert z.shape == (2, 256)
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(2))
        expected = price.query(z, 0, 512)
        np.save(tmp_path / "z.npy", z.numpy(), allow_pickle=False)
        assert tuple(inspect.signature(price.forward).parameters) == ("z",)
        assert tuple(inspect.signature(price.query).parameters) == (
            "z",
            "start",
            "stop",
        )
        state = price.state_dict()
        del enc, p, z, price
        standalone = PriceProbe()
        standalone.load_state_dict(state)
        saved = torch.from_numpy(np.load(tmp_path / "z.npy", allow_pickle=False))
        got = standalone.query(saved, 199, 305)
        torch.testing.assert_close(got, expected[:, 199:305], atol=0, rtol=0)
        torch.testing.assert_close(
            standalone.query(saved.flip(0), 199, 305), got.flip(0), atol=0, rtol=0
        )
        assert not torch.equal(got[0], got[1])
        with pytest.raises(ValueError):
            standalone.query(saved, 0, 513)


def test_no_masked_close_leaks_to_right_gap():
    torch.manual_seed(42)
    enc = Encoder().eval()
    p = sample(1)
    q = p.copy()
    q[:, 128:192] *= 2
    assert not torch.equal(x(p)[:, 192, 0], x(q)[:, 192, 0])
    with torch.no_grad():
        torch.testing.assert_close(
            enc(x(p), hole=(128, 192)), enc(x(q), hole=(128, 192)), rtol=0, atol=0
        )
        assert not torch.equal(enc(x(p)), enc(x(q)))
        for n in (1, 64, 96, 160, 256, 384, 512):
            assert enc(x(p[:, -n:])).shape == (1, 256)


def test_six_routes_share_one_encoder():
    torch.manual_seed(43)
    enc = Encoder()
    tasks = Signals()
    p = sample(12, 513)
    fields = x(p[:, 1:])
    prev, now = enc(x(p[:, :-1])), enc(fields)
    holes = [(32, 96), (256, 320)]
    masked = [enc(fields, hole) for hole in holes]
    # Artificial roles and targets check connectivity only, not example accuracy.
    terms = tasks(
        prev=prev,
        now=now,
        masked=masked,
        holes=holes,
        fields=fields,
        raw_ohlc=torch.tensor(p[:, 1:]),
        delta_truth=torch.randn(len(p), 6),
        allowed=torch.ones(len(p), len(p), dtype=torch.bool),
    )
    taps = dict(
        content=[now],
        delta=[prev, now],
        mask=masked,
        similarity=masked,
        relations=[now],
        example=[now],
    )
    assert set(taps) == set(terms)
    for name, term in terms.items():
        grads = torch.autograd.grad(
            term, taps[name] + [enc.token.weight], retain_graph=True
        )
        assert all(torch.isfinite(g).all() and g.norm() > 0 for g in grads), name
    # This sum only tests that one backward call works, not task weighting.
    sum(terms.values()).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in enc.parameters()
    )


def test_47_plus_59_breakout_collision_is_removed_at_input():
    p = np.full((2, 512, 4), 100.0, dtype="f8")
    p[:, 0, 1] = 104.0
    p[:, 25, 2] = 99.0
    p[:, 47, 1] = [105.0, 103.0]
    p[:, 48:] = 106.0
    p[:, 48, 0] = p[:, 48, 2] = 100.0
    assert x(p)[0, 47, 2] != x(p)[1, 47, 2]
    recovered = np.round(restore(x(p).numpy(), p[:, 0, 0]), 4)
    high = recovered[:, :47, 1].max(1, keepdims=True)
    np.testing.assert_array_equal((recovered[:, 47:106, 1] > high).argmax(1), [0, 1])
    np.testing.assert_array_equal((recovered[:, 47:106, 3] > high).argmax(1), [1, 1])


def test_projection_receives_double_and_only_hiddens_drop_precision():
    p = sample(1) * 100.0
    model = Encoder().eval()
    seen = []
    handle = model.token.register_forward_pre_hook(
        lambda _, args: seen.append(args[0].detach().clone())
    )
    with torch.no_grad():
        with pytest.raises(TypeError, match="double precision"):
            model(x(p).float())
        z = model(x(p))
    handle.remove()
    assert (
        len(seen) == 1 and seen[0].dtype == torch.float64 and z.dtype == torch.float32
    )
    recovered = restore(torch.sinh(seen[0]).numpy(), p[:, 0, 0])
    np.testing.assert_array_equal(np.rint(recovered * 1e4), p * 1e4)
    assert (
        np.count_nonzero(
            np.rint(restore(relative(p).astype("f4"), p[:, 0, 0]) * 1e4) != p * 1e4
        )
        > 0
    )
