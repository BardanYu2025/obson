import math

import numpy as np
import pytest
import torch
from src.inference import search
from src.loss import batch, distances, pair_nll, parts, prices, question_loss
from src.model import FF, Experts, Network, PriceDecoder, elapsed, rotary
from src.package import pack, unpack
from src.prices import inputs, quotes, targets
from src.topics import describe, event
from src.train import fingerprint

from .synthetic import Stub

torch.set_num_threads(4)
cpu = torch.device("cpu")


def test_roll_and_microbatch():
    s = Stub()
    a, m = s.draw(1)
    d = batch(s.m, a, 43, cpu)
    assert d["x"].shape == (32, 512, 6)
    assert torch.equal(d["x"][:16, 2:], d["x"][16:, 1:-1])
    assert not d["x"][:, 0, 3:].any()
    assert d["questions"].shape == (32, 48, 4)
    assert torch.all(d["questions"][:, 12:24, 1] + 1 == d["questions"][:, 24:36, 0])
    for x in d["questions"][:, :12]:
        assert len(set(map(tuple, x.tolist()))) == 12
    z = torch.randn(32, 32, 256)
    d["z"] = z
    expected = distances(z, m)
    for size in (4, 8, 16):
        collected = [[], []]
        indices = []
        for b, r in parts(d, m, size):
            assert len(b["x"]) == 2 * size
            assert torch.equal(b["x"][:size, 2:], b["x"][size:, 1:-1])
            indices.extend(b["z"][:, 0, 0].tolist())
            for i, values in enumerate(distances(b["z"], r)):
                collected[i].extend(values)
        assert sorted(indices) == sorted(z[:, 0, 0].tolist())
        for ref, g in zip(expected, collected):
            assert len(g) == 2
            torch.testing.assert_close(torch.stack(ref), torch.stack(g))


def test_gap_and_phase():
    t = torch.tensor([[1, 6, 11, 106]])
    g = elapsed(t, torch.tensor([5]))
    assert g[0, 2, 0] == 0 and g[0, 3, 1].item() == pytest.approx(math.log1p(90) / 8)
    x = torch.randn(2, 8, 4, 64)
    p = torch.arange(4)

    def dot(p):
        h = rotary(x, p)
        return h @ h.transpose(-1, -2)

    torch.testing.assert_close(dot(p), dot(p + 37), atol=5e-5, rtol=1e-5)
    m = Stub().m
    rows = m.bars[:2, :512]
    assert inputs(rows, [1, 1])[0, 200, 5] == pytest.approx(math.log1p(90) / 8)


def test_path_reconciliation_and_overlap():
    raw = Stub().m.bars[:2]
    y = torch.tensor(
        targets(np.concatenate((raw[:, :512], raw[:, 1:]))["value"][:, :, :4])
    )
    d = PriceDecoder()
    level = y[:, :, 0].float()
    change = level.diff(dim=1, prepend=torch.zeros_like(level[:, :1]))
    torch.testing.assert_close(d.reconcile(level, change), level, atol=0.003, rtol=1e-5)
    assert prices((y.float(), level, change), y.float()).max() < 1e-7
    np.testing.assert_allclose(
        quotes(y[:2], torch.tensor(raw["value"][:, 0, 0].copy())),
        raw["value"][:, :512, :4],
        rtol=1e-10,
    )
    z = torch.randn(2, 32, 256)
    fields = d(z)[0]
    out = quotes(fields, torch.ones(2))
    o, h, lower, c = out.unbind(-1)
    assert (
        (o[:, 0] == 1).all()
        and (h >= torch.maximum(o, c)).all()
        and (lower <= torch.minimum(o, c)).all()
    )


def test_drawdown_joint_location_matches_enumeration():
    for values in ([0, -4, 4, 0, 1], [5, 5, 4, 5, 4], [0, 1, 2, 3, 4], [1, 1, 1, 1, 1]):
        path = torch.tensor(values, dtype=torch.double)
        for start in [0, 1, 2]:
            logits = torch.randn(2, 5, requires_grad=True)
            mask = torch.arange(5) >= start
            nll = pair_nll(logits, path, mask)
            pairs = [(i, j) for j in range(start, 5) for i in range(start, j + 1)]
            peak = max(values[i] - values[j] for i, j in pairs)
            score = torch.stack([logits[0, i] + logits[1, j] for i, j in pairs])
            hit = torch.tensor([values[i] - values[j] == peak for i, j in pairs])
            expected = score.logsumexp(0) - score[hit].logsumexp(0) if peak > 0 else 0.0
            assert nll.item() == pytest.approx(
                float(torch.as_tensor(expected).detach()), abs=2e-6
            )
            nll.backward()
            assert torch.isfinite(logits.grad).all()


def test_no_drop_or_nan_on_flat_paths():
    s = Stub()
    d = batch(s.m, s.draw(1)[0][:1], 9, cpu)
    logits = [
        torch.zeros(*shape, requires_grad=True)
        for shape in [(2, 36, 10), (2, 12, 4, 512), (2, 12, 2)]
    ]
    loss = sum(
        v.sum() for v in question_loss(logits, d["path"] * 0, d["questions"])[:3]
    )
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(x.grad).all() for x in logits)


def test_order_changes_sign_and_no_flat_division():
    v = describe(np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 1.0, 1.0]]))
    assert v[0, 2] == 0.25 and v[1, 2] == -0.25 and not v[2].any()
    assert np.array_equal(v[0, [0, 1, 21, 22]], v[1, [0, 1, 21, 22]])


def test_transfer_label_boundaries():
    raw = np.ones((4, 128, 4)) * 100
    raw[:, :96, 1] = 101
    raw[:, :96, 2] = 99
    raw[:3, 96:112] = 102
    raw[1, -1] = 102
    raw[2, 100] = 98
    labels, d = event(raw)
    assert labels.tolist() == [0, 1, -1, -1]
    assert d.tolist() == [1, 1, 0, 0]


def test_router_isolation_and_feedback():
    e = Experts(FF(512, 1536))
    x = torch.randn(4, 6, 512)
    y = e(x)
    assert e.loads.sum() == 48
    torch.testing.assert_close(y, e(x.flip(0)).flip(0))
    e.loads.copy_(torch.tensor([0, 8, 8, 16]))
    e.balance()
    assert e.priority[0] > 0 and e.priority[-1] < 0 and not e.loads.any()
    e.eval()
    e(x)
    assert not e.loads.any()


def test_parameter_match():
    torch.manual_seed(42)
    n = Network("dense")
    a = fingerprint(n)
    w = n.encoder.trunk.blocks[5].ff.down.weight[:, :1024].detach().clone()
    del n
    torch.manual_seed(42)
    n = Network("moe")
    b = fingerprint(n)
    assert len(n.routers()) == 2 and b["common"] == a["common"]
    assert b["parameters"] - a["parameters"] == 1576960
    assert torch.equal(n.routers()[0].common.down.weight, w)


def test_separate_search_distances():
    q = np.ones((1, 256), np.float16)
    x = np.concatenate((q, -q))
    x[0, 192:] *= -1
    x[1, 192:] = 1
    assert search(q, x).argmin() == 0 and search(q, x, True).argmin() == 1
    with pytest.raises(ValueError):
        search(q, x[:, 1:])


def test_archive_receipt(tmp_path):
    f = tmp_path / "a"
    f.write_bytes(b"x")
    file = tmp_path / "packed.tar.gz"
    r = pack(file, {"run/a": f}, {})
    unpack(file, r, tmp_path / "out")
    assert (tmp_path / "out/run/a").read_bytes() == b"x"
    file.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        unpack(file, r, tmp_path / "bad")


def test_question_diagnostic_reads_only_persisted_rows():
    from src.diagnostics import question_checks
    from src.model import Questions

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.questions = Questions()

        def direct(self, z):
            return z[:, 28:, :23]

    rows = [(0, 0), (1, 0)]
    state = np.random.default_rng(2).normal(size=(2, 32, 256)).astype("f2")
    audit = question_checks(Probe(), Stub.m, rows, 1, state, cpu)
    assert set(audit) == {"state", "rotated", "empty"}
    assert audit["state"] != audit["rotated"]
    assert all(np.isfinite(list(r.values())).all() for r in audit.values())


def test_triplet_partition_invariance_of_full_objective():
    from src.loss import losses

    s = Stub()
    addr, m = s.draw(1)
    d = batch(s.m, addr, 17, cpu)

    class Fixed:
        # A small deterministic readout checks the entire training aggregation.
        def encoder(self, x, t, p):
            return x[:, :32, :1] * torch.linspace(-1, 1, 256)

        def decoder(self, z):
            path = z[:, 0, :1].expand(-1, 512)
            return path[:, :, None].expand(-1, -1, 4), path, path

        def questions(self, z, q, k):
            return (
                z[:, :1, :10].expand(-1, 36, -1),
                z[:, 0, 0, None, None, None].expand(-1, 12, 4, 512),
                z[:, :12, :2],
            )

        def direct(self, z):
            return z[:, 28:, :23]

    def logical(size):
        return sum(losses(Fixed(), b, r, [0.1, 0.1])[0] for b, r in parts(d, m, size))

    for k in (4, 8):
        torch.testing.assert_close(logical(k), logical(16))


def test_immediate_unchanged_suffix_and_causal_prefix():
    from src.model import Backbone

    torch.manual_seed(3)
    model = Backbone().eval()
    x = torch.randn(1, 24, 6)
    p = torch.tensor([1])
    t = torch.arange(24)[None, :]
    y = x.clone()
    y[:, 12:] = 0
    with torch.no_grad():
        a = model(x, t, p)
        b = model(y, t, p)
    torch.testing.assert_close(a[:, :12], b[:, :12], atol=0, rtol=0)
    assert not torch.equal(a[:, 12:], b[:, 12:])
