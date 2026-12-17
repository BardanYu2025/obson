import numpy as np
import pytest
import torch
from src.lift import Memory, Screen, make_views, pack, unpack
from src.market import channel
from src.relative import relative, restore
from src.run import audit
from src.score import choices, decide, paired, assess
from src.synthetic import TASKS, train_batch, episode

torch.set_num_threads(2)


def batch():
    return train_batch(np.random.default_rng(331), 4)


def test_clean_inverse_and_scale_and_gap():
    torch.manual_seed(7)
    m = Memory()
    prev, x, *_ = batch()
    assert not prev[:, 0, 0].any() and not x[:, 0, 0].any()
    assert torch.equal(prev[:, 2:], x[:, 1:-1])
    assert torch.equal(pack(*unpack(x)), x.flatten(1))
    p = restore(x.numpy(), np.full(4, 1e5))
    np.testing.assert_allclose(relative(p * 2.0), x.numpy(), atol=1e-9, rtol=0)
    torch.testing.assert_close(m.inverse(m(x)), x, rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        m.inverse(m(x).float())


def test_views_and_hidden_boundaries():
    prev, x, choose, shared, _ = batch()
    for share, k in [(shared, 128), (torch.zeros_like(shared), 0)]:
        a, b, ma, mb = make_views(x, choose, share)
        assert ma.sum() == mb.sum() == 256 and (ma & mb).sum() == k
        assert not a[:, ::4, 0].any() and not b[:, ::4, 0].any()
        for j, mask in enumerate((ma, mb)):
            q = restore(x.numpy(), np.full(4, 1e5))
            q[:, ~mask.numpy()] *= 2
            alt = torch.from_numpy(relative(q))
            assert torch.equal(
                make_views(alt, choose, share)[j],
                make_views(
                    torch.from_numpy(relative(restore(x.numpy(), np.full(4, 1e5)))),
                    choose,
                    share,
                )[j],
            )


def test_six_gradients():
    for disjoint in (False, True):
        torch.manual_seed(989)
        m = Screen()
        vals = list(batch())
        if disjoint:
            vals[3] = torch.zeros_like(vals[3])
        loss = m.losses(*vals)
        check = audit(m, loss)
        assert len(check["weighted"]) == 6 and min(check["weighted"]) > 0
        loss.sum().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in m.parameters()
        )


def test_disjoint_candidates_share_same_multiset():
    for task in TASKS:
        x, k = episode(np.random.default_rng(36), task)
        assert x.shape == (7, 512, 4) and 0 <= k < 6
        assert not np.isin(x[0, :, 1], x[1, :, 1]).any()
        for other in x[2:]:
            assert sorted(map(tuple, other)) == sorted(map(tuple, x[1]))
            assert np.array_equal(other[:16], x[1, :16]) and np.array_equal(
                other[-16:], x[1, -16:]
            )
        assert len({v.tobytes() for v in x[1:]}) == 6


def test_scores_and_ties():
    np.testing.assert_allclose(choices(np.ones((7, 256)), np.array([2])), 1 / 6)
    p = np.r_[np.eye(6)[4:5], np.eye(6)]
    assert choices(p, [4]).item() == 1.0
    assert choices(p, [2]).item() == 0.0
    y = np.arange(512, dtype=float)[None, :]
    keep = np.tile(np.arange(8) < 4, 64)
    assert channel(y, keep)[0] == 1 and channel(np.zeros_like(y), keep)[0] == 0.5
    assert paired(np.zeros((3, 8)), np.zeros((3, 8)))["ci95"] == [0.0, 0.0]


def test_serialization_and_gate():
    rng = np.random.default_rng(4641)
    xx = np.stack([episode(rng, "duration")[0] for _ in range(3)])
    _, error = assess(Memory(), [("duration", xx, np.array([1, 2, 1]))], True)
    assert error["max_abs_log_bp"] < 1e-8
    sample = {
        method + task: np.zeros(16)
        for method in ("raw_", "path_", "multiscale_", "")
        for task in TASKS
    }
    win = {task: np.ones(16) for task in TASKS}
    rows = {i: dict(initial=sample, overlap=sample, disjoint=win) for i in (42, 43)}
    assert decide(rows, dict(blocks=20, lower95=[0.6, 0.4]))["qualified"] == [
        "disjoint"
    ]
    rows[42]["disjoint"] = sample
    assert not decide(rows, dict(blocks=20, lower95=[0.6, 0.4]))["qualified"]
