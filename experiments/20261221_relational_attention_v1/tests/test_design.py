import numpy as np
import torch
from src.attention import Memory, basis, timeline
from src.data import batches, make, clear, drop
from src.artificial import tape
from src.audit import check
from src.train import update, contour
from src.exam import siblings, wick, mirror, exam
from src.market import observe


def test_basis_and_integer():
    p = basis()
    assert torch.equal(p.T @ p, 512 * torch.eye(32) - 1)
    q = make(tape(8, 333)[:, :513])
    q[0, -1] = torch.tensor([-20000, -10, 21000, 400])
    q[1, -1] = torch.tensor([150000, 999, 5, 200000])
    q[1, 346, 1] = 100000
    for mode in (False, True):
        net = Memory()
        with torch.no_grad():
            for param in net.parameters():
                param.uniform_(-1.7, 1.7)
        assert check(net, q, mode).shape == (len(q), 3)


def test_constant_and_masks():
    x, _, _, seen = next(batches(99))
    net = Memory()
    for direction in (-1, 1):
        steps = (
            torch.tensor(
                [direction * 100, 0, 100 * (direction < 0), 100 * (direction > 0)]
            )
            .float()
            .expand(2, 513, 4)
        )
        curr = steps[:, 1:]
        assert (net(curr, True) - net(steps[:, :512], True)).abs().max() == 0
        assert torch.equal(
            (net(curr, True) - net(drop(curr), True))[:, -1], curr[:, -1]
        )
    # Hidden prices altered, posthole previous close altered accordingly.
    y = x.clone()
    y[~seen] += 1000
    reset = seen[:, 1:] & ~seen[:, :-1]
    y[:, 1:, :2][reset] -= 500
    assert torch.equal(clear(x, seen), clear(y, seen))
    for size in (2, 9, 64, 512):
        valid = torch.arange(512)[None, :].expand(len(x), -1) >= 512 - size
        v = clear(x, valid)
        f = v.clone()
        f[:, -1] = 0
        assert torch.equal(net(v, True, valid)[:, -1], x[:, -1])
        assert not net(f, True, valid)[:, -1].any()
        assert torch.equal(
            net.offset(v, True, valid),
            net.offset(
                v
                + torch.tensor([0, 1, 0, 0]) * (torch.arange(512) < 511)[None, :, None],
                True,
                valid,
            ),
        )


def test_gates():
    batch = next(batches(7))
    for mode in (False, True):
        results = []
        for flow in (False, True):
            torch.manual_seed(1)
            net = Memory()
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            row, g = update(net, opt, batch, (mode, flow), True)
            assert all(v > 0 or i == 3 and not flow for i, v in enumerate(g))
            assert (g[3] > 0) == flow
            results.append(row[:5])
        assert results[0] == results[1]


def test_exam():
    q = siblings(4, 13, [1], True)[0]
    assert torch.equal(timeline(q)[:3, :511, 1].amax(1), torch.tensor([100, 200, 400]))
    assert torch.equal(mirror(mirror(q)), q)
    assert torch.equal(q[:, :-1].sum(1)[0], q[:, :-1].sum(1)[1])
    assert contour(q).unique(dim=0).shape[0] == 4
    for w in (8, 32, 128, 512):
        assert q[:, -w:, :2].sum(1).unique(dim=0).shape[0] == 1
    a = siblings(12, 2, [2, 12])
    b = wick(a)
    assert torch.equal(b[:, 0, :, 0], b[:, 1, :, 0])
    p = timeline(a.flatten(0, 1)).numpy() / 100
    obs, v = observe(p)
    assert v[:, 0].max() < 1e-8 and obs.shape == (24, 10)
    from src.data import CFG

    n = CFG["calibration"]
    with torch.no_grad():
        mock = (
            siblings(n + 6, 13, [2]),
            make(tape(n * 4 + 24, 47)[:, :512]),
            make(tape(2, 9)[:, :513]),
        )
        for net in (None, Memory()):
            scores = exam(net, True, mock)
            assert scores["role"].shape == (6,) and scores["delta_role"].shape == (6,)
            assert all(np.isfinite(v).all() for v in scores.values())
