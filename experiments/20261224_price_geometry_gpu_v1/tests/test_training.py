import copy
import numpy as np
import pytest
import torch
from types import SimpleNamespace
from src.train import (
    initialize,
    update,
    backward,
    targets,
    fingerprint,
    price_errors,
    rate,
)
from src.net import relative, independent
from src.questions import interactions

torch.set_num_threads(1)


def fixture():
    tape = np.ones((1500, 5), dtype="i8")
    rng = np.random.default_rng(68)
    c = 1_000_000 + rng.integers(-600, 601, len(tape)).cumsum()
    o = np.roll(c, 1)
    tape[:, 1:] = np.stack([o, np.maximum(o, c) + 100, np.minimum(o, c) - 180, c], -1)
    data = SimpleNamespace(tape=tape, scale=np.full((3, 6, 2), 7.0))
    rows = np.array(
        [
            [0, 512, 0],
            [12, 107, 1],
            [95, 65, 2],
            [320, 1, 2],
            [122, 18, 0],
            [208, 2, 0],
            [77, 476, 1],
        ]
    )
    return data, rows


def test_padding_and_alignment():
    data, rows = fixture()
    sys, _ = initialize(873, "cpu")
    q = torch.tensor(data.tape[:512, 1:] / 1e4).expand(len(rows), -1, -1)
    x, mask, a = relative(q, torch.tensor(rows[:, 1]))
    y, keep = targets(x, torch.tensor(rows[:, 1]))
    z = sys.price.encode(x, mask)
    out = sys.price.decode(z, mask)
    for j, n in enumerate(rows[:, 1]):
        c = sys.price.encode(x[j : j + 1, -n:], mask[j : j + 1, -n:])
        d = sys.price.decode(c, mask[j : j + 1, -n:])
        torch.testing.assert_close(c, z[j : j + 1], atol=3e-5, rtol=1e-4)
        torch.testing.assert_close(d, out[j : j + 1, -n:], atol=0.001, rtol=1e-4)
        assert keep[j].sum() == sum(2 * (n // s) for s in [16, 32, 64, 128, 256, 512])
        if n >= 16:
            values = np.concatenate(
                [
                    interactions(q[j, -(n // s * s) :].numpy(), s)[::-1].ravel()
                    for s in [16, 32, 64, 128, 256, 512]
                    if n >= s
                ]
            )
            np.testing.assert_allclose(
                y[j, keep[j]].numpy(), values, atol=0.0001, rtol=0.0001
            )
    dirty = x.clone()
    dirty[~mask] = 997
    torch.testing.assert_close(z, sys.price.encode(dirty, mask), atol=0, rtol=0)
    assert price_errors(out, x, mask)[~mask].sum() == 0
    saved = torch.cat(
        (torch.tensor(rows[:, 1, None]).float(), a[:, None].float(), sys.change(z)), 1
    )
    out2, m, p = independent(sys, saved)
    assert (out2 - out).abs().max() < 0.001
    assert torch.all(
        p[torch.arange(len(a)), 512 - torch.tensor(rows[:, 1]), 0] == a.float().double()
    )
    with pytest.raises(ValueError):
        independent(sys, saved[:, :-1])


def test_identical_price_update_without_auxiliary():
    data, r = fixture()
    sys, opt = initialize(873, "cpu")
    copy_price = copy.deepcopy(sys.price)
    control = torch.optim.AdamW(
        copy_price.parameters(), lr=rate(1), weight_decay=0.0, foreach=False
    )
    from src.batches import chunks

    for raw, lengths, _ in chunks(data.tape, r, 1024):
        x, mask, _ = relative(torch.tensor(raw), torch.tensor(lengths.copy()))
        err = price_errors(copy_price.decode(copy_price.encode(x, mask), mask), x, mask)
        (err.sum() / sum(4 * n - 1 for n in r[:, 1])).backward()
    torch.nn.utils.clip_grad_norm_(copy_price.parameters(), 1.0, foreach=False)
    control.step()
    before = fingerprint(sys.fixed)
    rec = update(sys, opt, data, r, 1024, 1, True)
    assert rec["loss"]["fixed"] == rec["loss"]["learned"]
    assert fingerprint(sys.fixed) == before != fingerprint(sys.change)
    assert fingerprint(sys.head["fixed"]) == fingerprint(sys.head["learned"])
    assert fingerprint(copy_price) == fingerprint(sys.price)
    assert fingerprint(control.state_dict()) == fingerprint(opt["price"].state_dict())


def test_masks_denominator_and_freeze():
    s, _ = initialize(874, "cpu")
    lens = torch.tensor([512, 18, 130, 1])
    x = torch.randn(4, 512, 4)
    y, mask = targets(x, lens)
    m = torch.randn(4, 4094, requires_grad=True)
    scale = torch.rand(3, 6, 2) + 1
    k = torch.tensor([0, 1, 2, 1])
    losses = s.losses(m, y, mask, k, scale)
    for key, v in s.features(m).items():
        e = s.head[key](v) - y
        start = 0
        vals = []
        for j, n in enumerate([32, 16, 8, 4, 2, 1]):
            for h in [0, 1]:
                sl = slice(start + h, start + 2 * n, 2)
                vals.append(
                    (e[:, sl] / scale[k, j, h, None])[mask[:, sl]].square().mean()
                )
            start += 2 * n
        torch.testing.assert_close(losses[key], torch.stack(vals).mean())
    sum(losses.values()).backward()
    assert m.grad is None
    assert all(p.grad is None for p in s.fixed.parameters())
    data, r = fixture()
    backward(s, data, r, 512, True)
    assert abs(rate(17661) - 0.0000125) < 1e-10


def test_slice_invariance_and_stop_at_no_labels():
    from src.train import backward

    d, rows = fixture()
    sys, _ = initialize(874, "cpu")
    backward(sys, d, rows, 512)
    ref = {
        k: torch.cat([v.grad.flatten() for v in ps]) for k, ps in sys.groups().items()
    }
    backward(sys, d, rows, 2048)
    for k, ps in sys.groups().items():
        v = torch.cat([p.grad.flatten() for p in ps])
        assert (ref[k] - v).norm() / v.norm() < 0.002
    short = rows[rows[:, 1] < 16]
    losses = backward(sys, d, short, 512)
    for name in ("direct", "fixed", "learned"):
        assert float(losses[name]) == 0.0
    assert fingerprint(sys.change) == fingerprint(sys.fixed)
