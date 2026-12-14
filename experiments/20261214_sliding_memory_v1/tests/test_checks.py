import json
from pathlib import Path
import numpy as np
import torch
import pytest
from src.signals import crop, make, pack, SWAPS, PATTERNS
from src.fit import init, fingerprint, train_one
from src.net import motion_loss
from src.judge import choice, diversity, location

torch.set_num_threads(2)
cfg = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/design.json").read_text()
)


def test_isolation():
    assert not {tuple(v) for v in PATTERNS} & {
        tuple(v) for q in SWAPS.values() for v in q
    }
    d = make(281, 1, 10)
    e = make(281, 1, 10)
    assert all(torch.equal(x, y) for x, y in zip(d, e))
    assert not torch.equal(d[0], make(282, 1, 10)[0])


@pytest.mark.parametrize("task", SWAPS.keys())
def test_counterfactual(task):
    x, a, o = make(485, 1, 32, task)
    assert torch.equal(x[:, :, 0, :, [0, 2, 3]], x[:, :, 1, :, [0, 2, 3]])
    assert (x[..., 1] >= x[..., [0, 3]].amax(-1)).all()
    assert (x[..., 2] <= x[..., [0, 3]].amin(-1)).all()
    for b, start, ofs in zip(x, a, o, strict=True):

        def bag(t):
            return sorted(map(tuple, t.numpy()))

        for k in range(2):
            left, right = b[:, k]
            assert bag(left) == bag(right)
            assert bag(left[start : start + 64]) == bag(right[start : start + 64])
            diff = (left != right).any(1).nonzero().flatten()
            assert (
                len(diff) > 0
                and diff.min() >= start + ofs
                and diff.max() < start + ofs + 16
            )
            assert (left[0] == right[0]).all() and (left[-1] == right[-1]).all()
            assert torch.equal(left[start + ofs + 4], right[start + ofs + 4])


def test_two_views_native_and_reset():
    x, a = make(3457, 11, 8)
    a[:2] = torch.tensor([1, 448])
    p, s, i, place = pack(x, a)
    assert torch.equal(i[:8], i[8:] + 1)
    assert torch.allclose(
        crop(p, i)[:, :, :4],
        place[:, 0, None, None] + place[:, 1, None, None] * s.repeat(2, 1, 1)[:, :, :4],
        atol=1e-5,
    )
    assert not s[:, 0, 4:].any()
    xx = x.clone()
    xx[torch.arange(len(a)), a - 1] += 50
    assert torch.equal(pack(xx, a)[1], s)
    assert torch.isfinite(pack(torch.zeros_like(x), a)[1]).all()


def test_read_only_z_and_address():
    net, _, _ = init(901, "cpu", cfg)
    x, a = make(562, 3, 8)
    p, s, i, t = pack(x, a)
    z = net.enc(p)
    h = net.query(z, i)
    p.zero_()
    s.zero_()
    assert torch.equal(h[0], net.query(z.detach().clone(), i)[0])
    assert not torch.equal(h[0], net.query(z, i.flip(0))[0])


def test_log_change_adds_and_absolute_is_not_abs_sum():
    a = torch.tensor([0.0, 0.9, 0.3, 0.9, 0.0])
    d = a.diff()
    assert torch.isclose(d.sum(), torch.tensor(0.0))
    assert torch.isclose(d.abs().sum(), torch.tensor(3.0))

    class Fake:
        def __init__(self):
            c = a.repeat(13)[:64]
            self.c = c
            self.motion = {
                "64": lambda z: torch.cat(
                    [c[0:1], torch.stack((c.diff(), c.diff().abs()), 1).flatten()]
                )[None]
            }

    f = Fake()
    p = torch.zeros(1, 64, 6)
    p[:, :, 3] = f.c
    assert motion_loss(f, p, p).max() < 1e-9


@pytest.mark.parametrize("arm", cfg["arms"].keys())
def test_gradients_and_teacher(arm):
    net, teacher, opt = init(902, "cpu", cfg, arm.startswith("rolling_"))
    assert fingerprint(net.enc) == fingerprint(teacher)
    data = pack(*make(833, 1, 12))
    saved = fingerprint(teacher)
    _, row = train_one(net, teacher, opt, data, cfg["arms"][arm], cfg, True)
    assert row["gradient_residual"] < 2e-4 and fingerprint(teacher) != saved
    assert all(v.grad is None for v in teacher.parameters())
    assert ("net" in row["before"]) == bool(cfg["arms"][arm][0])
    assert ("price" in row["before"]) == bool(cfg["arms"][arm][1])
    assert row["before"]["align"] > 0


def test_no_extra_information():
    y = torch.randn(10, 2, 64)
    assert (choice(y, y) == 1).all() and (choice(y.flip(1), y) == 0).all()
    assert (choice(y[:, :1].expand_as(y), y) == 0.5).all()
    assert diversity(torch.ones(128, 192))["sd"] == 0
    assert diversity(torch.eye(64))["rank"] > 62
    net, _, _ = init(75, "cpu", cfg)
    x, i = make(351, 5, 16)
    # Identical child candidates. If ties are incorrectly taken as argmax this would be one.
    assert np.isclose(location(net, i, x * 0, torch.ones(16, 192)), 0.125)
