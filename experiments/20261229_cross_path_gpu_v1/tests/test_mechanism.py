import numpy as np
import pytest
import torch
from src.bank import Bank, check_changes
from src.questions import coordinates, kernel, prompts, schedule, TRAIN, TEST
from src import train
from src.train import fresh, checkpoint, reload, states, losses, update, contrast
from src.writer import Axis, standardize, transform, reverse
from src.identity import CFG, read


def quotes(n=5):
    g = torch.Generator().manual_seed(92)
    p = torch.randn(n, 512, 4, generator=g, dtype=torch.double).cumsum(1) * 0.002
    p[:, :, 1] = p.max(2).values
    p[:, :, 2] = p.min(2).values
    return p + 4.5


@pytest.mark.parametrize("n", TRAIN + TEST)
def test_geometry(n):
    x = quotes()
    y = prompts(x, n)
    check_changes(x, y, n)
    torch.testing.assert_close(y[:, :, :-n], x[:, None, :-n].expand(-1, 6, -1, -1))
    a = coordinates(x, n)
    for i in range(6):
        k = i // 3
        u = coordinates(y[:, i], n)
        ref = a[:, k].clone()
        if i % 3 != 0:
            ref[:, 0] *= -1
        if i % 3 != 1:
            ref[:, 1] *= -1
        torch.testing.assert_close(u[:, k], ref)
        torch.testing.assert_close(u[:, 1 - k], a[:, 1 - k])
    y[:, 0, -1, 1] = -9
    with pytest.raises(ArithmeticError):
        check_changes(x, y, n)


def test_kernel_distinct_and_explicit_tensor_product():
    a = coordinates(quotes(), 64)
    v = torch.einsum("bki,bkj->kbij", a[:, :, 0], a[:, :, 1]).flatten(2)
    torch.testing.assert_close(kernel(a[:2], a[2:]), v[:, :2] @ v[:, 2:].mT)


def test_matched_schedule():
    a = schedule(873)
    assert (a == schedule(873)).all() and not (a == schedule(874)).all()
    assert all(
        len(np.intersect1d(left, right)) == 0 for left, right in a.transpose(0, 2, 1, 3)
    )
    assert train.rate(0) == pytest.approx(0.00075) and train.rate(
        2999
    ) == pytest.approx(0.0000375)


def test_both_sides_and_wrong_labels():
    x = torch.randn(3, 9, 8, 17, dtype=torch.double, requires_grad=True)
    t = torch.randn(3, 2, 9, 9, dtype=torch.double)
    v = losses(x, t, "joint")
    assert v.shape == (3, 2)
    for i in range(3):
        for k in range(2):
            for j in range(9):
                row = x[i, j]
                p = 1 + 3 * k
                delta = (row[0] - row[p] - row[p + 1] + row[p + 2]) / 4
                scores = x[i, :, 7] @ delta
                if j == 0:
                    items = []
                items.append(torch.corrcoef(torch.stack([scores, t[i, k, j]]))[0, 1])
            torch.testing.assert_close(v[i, k], 1 - torch.stack(items).mean())
    v.mean().backward()
    assert (x.grad.norm(dim=-1) > 0).all()
    torch.testing.assert_close(
        losses(x, t, "mismatch"), losses(x, t.roll(1, -1), "joint")
    )
    x.grad = None
    losses(x, t, "plain").mean().backward()
    assert not x.grad[:, :, 1:7].count_nonzero()
    assert (x.grad[:, :, [0, 7]].norm(dim=-1) > 0).all()


def test_interaction_cancels_additive_and_recovers_joint():
    a, b, c = torch.randn(3, 2, 4, 5)
    t = torch.stack([c + a + b, c + a - b, c - a + b, c - a - b], 2)
    torch.testing.assert_close(contrast(t), torch.zeros_like(a))
    torch.testing.assert_close(
        contrast(t + torch.tensor([1, -1, -1, 1])[:, None] * a[:, :, None]), a
    )


@pytest.mark.parametrize("mode", CFG["modes"])
def test_gradient_restore(tmp_path, mode):
    seed = Axis(16, 873)
    seed.initialize()
    m, opt = fresh(seed.state_dict(), "cpu")
    x = torch.randn(3, 6, 8, 16)
    target = torch.randn(3, 2, 6, 6, dtype=torch.double)
    norm = standardize(x[:, :, 0].flatten(0, 1))
    sample = (x, target)
    history = [update(m, opt, norm, sample, mode, 0)]
    checkpoint(tmp_path, "locked", m, opt, norm, history, {})
    update(m, opt, norm, sample, mode, 1)
    other, op = fresh(seed.state_dict(), "cpu")
    with pytest.raises(AssertionError):
        reload(tmp_path, "wrong", other, op, norm)
    assert reload(tmp_path, "locked", other, op, norm)[0] == history
    update(other, op, norm, sample, mode, 1)
    assert states(other, op, 2) == states(m, opt, 2)
    y = x.flatten(0, 2).double()
    mats = other.matrices()
    torch.testing.assert_close(
        reverse(transform(y, mats).float().double(), mats), y, atol=1e-6, rtol=1e-6
    )


def test_fit_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "TOTAL", 4)
    monkeypatch.setitem(CFG, "steps_per_epoch", 2)
    monkeypatch.setitem(CFG, "curve", [0, 1, 2])
    x = torch.randn(12, 13)
    b = Bank(quotes(12), x, torch.randn(12, 3, 6, 13))
    ids = np.tile(np.arange(12).reshape(1, 3, 2, 2), (4, 1, 1, 1))
    args = (
        tmp_path,
        "x",
        "joint",
        b,
        ids,
        Axis(13, 22).state_dict(),
        standardize(x),
        {"train": [b.sample(ids[0])]},
    )
    train.fit(*args)
    saved = read(tmp_path / "training.json")
    assert len(saved["history"]) == 4 and len(saved["curve"]) == 3
    train.fit(*args)
    assert read(tmp_path / "training.json") == saved
    assert len(list(tmp_path.glob("*.pt"))) == 1
