import numpy as np
import torch
import pytest
from src.lift import Screen, reflection, make_views
from src.temporal import Cascade, Temporal, order_loss, residual
from src.run import ARMS, audit
from src.synthetic import train_batch
from src.panel import local_cases, local_score, intervened
from src.retain import quote_check
from src.questions import frames

torch.set_num_threads(2)


def fixture():
    torch.manual_seed(90)
    f = Screen("centered").requires_grad_(False)
    p, x, choice, share, noise = train_batch(np.random.default_rng(475), 3)
    return f, (p, x, choice, share.fill_(False), noise)


@pytest.mark.parametrize("name", list(ARMS))
def test_graph_precision_and_symmetry(name):
    f, items = fixture()
    m = Temporal(*ARMS[name][:2])
    f.memory = Cascade(f.memory, m)
    terms, z = f.losses(*items, also_state=True)
    x = items[1]
    torch.testing.assert_close(
        f.memory(reflection(x)), reflection(z), rtol=0, atol=1.0e-10
    )
    torch.testing.assert_close(f.memory.inverse(z), x, rtol=0, atol=1.0e-10)
    torch.testing.assert_close(f.memory.inverse(z[1:2]), x[1:2], rtol=0, atol=1.0e-10)

    def sums(z):
        return z.view(len(z), 512, 4)[..., 2:].sum(2)

    torch.testing.assert_close(sums(z), sums(f.memory.base(x)), rtol=0, atol=1e-12)
    assert len(audit(torch.cat([terms, order_loss(z, x).view(1)]), m)["norms"]) == 7
    q = quote_check(f.memory, dict(frames(5573, 2)))
    assert q["changed"] == 0


def test_local_question_identity():
    x, idx, y = local_cases(64, 551)
    assert np.all(np.sort(x[:, 1, :, 1], 1) == np.sort(x[:, 2, :, 1], 1))
    assert np.all(x[:, 1, :, [0, 2, 3]] == x[:, 2, :, [0, 2, 3]])
    for row in x:
        assert np.array_equal(np.sort(row[1, 1::2, 1]), np.sort(row[2, 1::2, 1]))
    f, _ = fixture()
    out = f.memory(torch.tensor(x.reshape(-1, 512, 4))).detach().numpy()
    assert np.all(local_score(out, idx, y)[0, ::2] == 0.5)
    assert intervened(f.memory)["other_rows_median"] == 0


def test_boundary_and_head_axes():
    # Impulse is visible outside a block only in full and pooled cross attention.
    z = torch.zeros(3, 512, 32, dtype=torch.double)
    v = z.clone()
    v[1, 0, 19] = 1.0
    m = Temporal("multi", 352)
    for kind in ["blocks", "local", "dense", "multi"]:
        out = m.attention(z, z, v, kind)
        assert not out[0].any() and not out[2].any()
        assert torch.all(out[1, :, :19] == 0) and torch.all(out[1, :, 20:] == 0)
        assert (out[1, :, 19] > 0).sum().item() == (16 if kind == "local" else 512)
        torch.testing.assert_close(
            out[1, :, 19].sum(), torch.tensor(1.0, dtype=torch.double)
        )


def test_mask_and_shift_and_hidden_order():
    f, items = fixture()
    old, x, c, share, _ = items
    left, right, a, b = make_views(x, c, share)
    assert a.sum() == b.sum() == 256 and not (a & b).any()
    changed = x.clone()
    changed[:, ~a, 1] += 100
    m = Cascade(f.memory, Temporal("multi", 32))
    assert torch.equal(m(left), m(make_views(changed, c, share)[0]))
    assert torch.equal(x[:, 1:-1], old[:, 2:])
    z = f.memory(x).view(3, 512, 4)
    torch.testing.assert_close(
        residual(x.asinh()[..., :2]), residual(z[..., :2]), atol=1.0e-11, rtol=0
    )


def test_same_episode_has_16_addresses():
    from src.panel import phase_cases, phase_controls, by_episode

    x, ix, y = phase_cases(5, 73510)
    assert np.all(ix[:, 0] % 16 == np.arange(80) % 16)
    w = x.reshape(5, 16, 3, 512, 4)
    np.testing.assert_array_equal(w[:, 1:, :, 2:], w[:, :-1, :, 1:-1])
    assert (np.ptp(y.reshape(-1, 16), axis=1) == 0).all()
    for i in range(80):
        assert (x[i, 1] != x[i, 2]).sum() == 2
    raw = phase_controls((x, ix, y))[3]
    assert by_episode(raw)["changes"] == 0
    assert by_episode(np.ones_like(raw))["crossing"] == [1.0, 1.0, 1.0]
