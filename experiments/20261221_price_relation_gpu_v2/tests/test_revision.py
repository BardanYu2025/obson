"""Synthetic independent regression checks for the second release."""

import copy
import numpy as np
import pytest
import torch
from src.data import batch
from src.evaluate import context_interval
from src.attention import Memory
from src.charts import raw_log, summarize, COLUMNS
from src.dynamics import Watch, schedule, support
from src.identity import CFG
from src.train import change_target, loss, same_new_bar
from src.questions import Questions
from src.safeguards import regress
from src.matrix import Matrix
from test_trial import inputs, panel


def test_old_collision_and_gradient_transport():
    torch.manual_seed(103)
    m = Memory()
    assert regress(m)["gap_locations_each_sign"] == 510
    q, seq = inputs()
    x = batch(q, seq[0])[0]
    # Deliberately put negative gaps in all 300 carriers. Upper bits must not enter learned values.
    x[:, 1:300, 1] = -100
    x[:, 1:300, 3] = 400
    z = m(x, True)
    assert torch.equal(m.recover(z, True), x)
    f = m.context(x, True)[0]
    projected = m.read(z)[:, :30]
    assert torch.equal(projected, f)
    v = torch.randn_like(f)
    for a, b in zip(
        torch.autograd.grad((f * v).sum(), m.parts()[0]),
        torch.autograd.grad((projected * v).sum(), m.parts()[0]),
    ):
        assert torch.equal(a, b)


def test_background_truth_and_sibling_address():
    q, s = inputs()
    x = batch(q, s[0])[0]
    p = panel(16)
    target = []
    for i, (_, off, *_) in enumerate(s[0].numpy()):
        g = p.grid[i, :, off : off + 512]
        v = g[:, -1, 3] - g[:, -2, 3]
        u = np.stack(
            [g[:, -2, 3] - g[:, 511 - k, 0] for k in [1, 8, 32, 128, 511]], axis=1
        )
        u = u / (np.sqrt([1, 8, 32, 128, 511]) * 150 + abs(u))
        target.extend((u - u[::-1]) * (v / (150 + abs(v)))[:, None])
    assert np.allclose(change_target(x).numpy(), target, atol=2e-7, rtol=0)
    z = change_target(x)
    # Independent additive counterexample, then a known history/current interaction.
    h = torch.arange(32).float()[:, None]
    f = x[:, -1, :1]
    swapped = f[torch.arange(32) ^ 1]
    assert not same_new_bar(h + f, h, h + swapped).count_nonzero()
    assert torch.equal(
        same_new_bar(h * f, 0 * h, h * swapped), (h - h[torch.arange(32) ^ 1]) * f
    )
    assert z.square().sum() > 0
    design = (np.array([0, 1]), np.array([[1, 1], [2, 0], [0, 2]]))
    assert context_interval(np.ones((2, 2)), design) == [0, 0, 0]
    assert context_interval(np.array([[0.5, 1], [0.25, 1]]), design)[1] > 0
    with pytest.raises(ValueError):
        context_interval(np.zeros((2, 2)), design)


@pytest.mark.parametrize("seed", [103, 104])
def test_separate_gradients_equal_uninstrumented_adamw(seed):
    torch.set_num_threads(1)
    m = Matrix(seed, torch.device("cpu"))
    q, s = inputs()
    b = batch(q, s[0])
    base = copy.deepcopy(m.nets["D"])
    m.advance(q, s, True)
    raw = raw_log(m)
    assert len(set(COLUMNS)) == len(COLUMNS) == 61
    summary = summarize(m, {}, raw)["gradient"][0]
    for j, (k, flags) in enumerate(CFG["arms"].items()):
        net = copy.deepcopy(base)
        optimizer = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], foreach=False)
        mix = []
        terms = loss(net, b, flags, mix)
        trunk = net.parts()[0]

        def flatten(xs):
            return torch.cat([p.detach().flatten().double() for p in xs])

        grads = torch.stack(
            [
                w * flatten(torch.autograd.grad(t, trunk, retain_graph=True))
                for w, t in zip(CFG["weights"], terms.unbind())
            ]
        )
        old = flatten(trunk)
        row = raw[0, j]
        parts = [
            0.1
            * float(flatten(torch.autograd.grad(t, trunk, retain_graph=True)).norm())
            for t in mix
        ]
        np.testing.assert_allclose(row[59:61], parts, rtol=1e-5, atol=1e-8)
        (terms @ terms.new_tensor(CFG["weights"])).backward()
        g = flatten([p.grad for p in trunk])
        for ps in net.parts():
            torch.nn.utils.clip_grad_norm_(ps, CFG["clip"])
        optimizer.step()
        assert all(
            torch.equal(v, w) for v, w in zip(net.parameters(), m.nets[k].parameters())
        )
        norm = grads.norm(dim=1)
        np.testing.assert_allclose(row[11:16], norm.numpy(), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(row[16:21], (norm / norm.sum()).numpy(), atol=1e-6)
        np.testing.assert_allclose(
            row[21:26], (grads @ g / g.square().sum()).numpy(), atol=1e-6
        )
        np.testing.assert_allclose(
            row[26:51], (grads @ grads.T).flatten().numpy(), atol=1e-6, rtol=1e-4
        )
        np.testing.assert_allclose(
            row[51:56], (-grads @ (flatten(trunk) - old)).numpy(), atol=1e-6
        )
        assert summary[k]["share"] == row[16:21].tolist()
        assert [v > 0 for v in row[11:16]] == [True, True, True, *flags]


def test_watch_addresses_and_state():
    p = panel(16)
    ca = Questions(panel(24, 432))
    fit, hold, off = schedule(ca)
    assert len(off) == 28 and not set(ca.p.block[fit]) & set(ca.p.block[hold])
    assert support(ca)["fit"]["pairs"] == len(fit)
    q, seq = inputs()
    watch = Watch(p, seq.numpy(), ca, torch.device("cpu"))
    assert torch.equal(watch.train[0], torch.cat([batch(q, s)[0] for s in seq]))
    trial = Matrix(103, torch.device("cpu"))
    hashes = trial.hashes()
    state = torch.get_rng_state()
    r = watch.snapshot(trial.nets["A"])
    assert state.equal(torch.get_rng_state()) and hashes == trial.hashes()
    assert 0 <= r["held"]["role"] <= 1
    assert "learned_order" in r["train"]
