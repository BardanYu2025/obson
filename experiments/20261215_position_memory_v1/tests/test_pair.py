import numpy as np
import pytest
import torch
from src import model, reference as ref, data, train
from src.identity import CFG
from src.operator import interval
from src.calendar import trading_calendar

DEV = torch.device("cpu")
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def synthetic():
    gen = np.random.default_rng(151215)
    length = 540
    products = 24
    runs = []
    n = length * products * 3
    bars = np.empty(n, dtype=data.DT)
    change = gen.normal(size=n)
    level = change.cumsum()
    o = level - change
    z = np.stack(
        [
            o,
            np.maximum(o, level) + gen.uniform(size=n),
            np.minimum(o, level) - gen.uniform(size=n),
            level,
        ],
        1,
    )
    bars["x"] = 0
    bars["x"][:, :4] = np.exp(z / 1.0e4) * 100
    for i in range(3 * products):
        start = i * length
        runs.append([str(i), "synthetic", CFG["periods"][i // products], "train", start, length])
        bars["m"][start : start + length] = np.arange(length) * 15 + i * 10000
    return bars, runs


def demo():
    x = torch.zeros(2, 512, 4)
    x[:, 416:] = 10
    x[:, [400, 415]] = torch.tensor([0.0, 10, 0, 10])
    x[:, 437] = torch.tensor([11, 11, 10, 10])
    x[:, 438] = torch.tensor([10, 12, 10, 10])
    for i, j in enumerate((401, 405)):
        x[i, j] = torch.tensor([0, 8, 0, 0])
        x[i, j + 1] = torch.tensor([1, 1, 0, 0])
    return x


def test_counterexample():
    x = demo()
    y, a = ref.truth(x.double().numpy(), 403, 512)
    assert list(y[:, 0]) == [-1, 1] and list(a[:, 0]) == [2, 8]
    features = model.prepare_features(x)
    for parent, _, child in features:
        assert torch.equal(parent[0], parent[1]) and not torch.equal(child[0], child[1])
    net = train.Pair(42, DEV).models[0]
    assert torch.equal(net.encode(x, True), net.encode(x, False))
    with torch.no_grad():
        for layer in (net.order, net.amplitude):
            layer[-1].weight.normal_(0, 0.1)
    ctrl, cand = net.encode(x, False), net.encode(x, True)
    assert torch.equal(ctrl[0], ctrl[1]) and not torch.equal(cand[0], cand[1])
    for v in net.query(ctrl, 403, 512, 7, 13):
        assert torch.equal(v[0], v[1])
    for v in (cand.float(), x, cand[:, :248]):
        with pytest.raises(ValueError):
            net.query(v, 403, 512, 7, 13)


def test_exact_order_amplitude():
    bars, _ = synthetic()
    x = data.windows(bars, [0, 541, 1100])
    a, b = model.lag_fields(torch.tensor(x))
    for s, e, k in [(0, 72, 24), (403, 512, 7), (163, 272, 13), (399, 502, 2)]:
        order = 0
        amp = 0
        for d in range(1, k + 1):
            order = order + a[:, s + d : e, :, d - 1].sum(1)
            amp = torch.maximum(b[:, s + d : e, :, d - 1].amax(1), torch.as_tensor(amp))
        y, t = data.targets(x, s, e, k)
        np.testing.assert_array_equal(y, np.sign(order.numpy()))
        np.testing.assert_allclose(t, amp.numpy())
    net = train.Pair(43, DEV).models[0]
    z = net.encode(torch.tensor(x).float(), True)
    assert z.dtype == torch.float16 and z.numel() * 2 == 3 * 512
    np.testing.assert_allclose(z.detach().numpy(), interval(x), atol=0.003)
    for (s, e), expected in zip(ref.ADDR, ref.analytic(z.detach().numpy()), strict=True):
        score, v = net.query(z, s, e, 7, 13)
        np.testing.assert_array_equal(ref.classify(score.detach().numpy()), expected[:, :2])
        np.testing.assert_allclose(v.detach().expm1().numpy(), expected[:, 2:], rtol=2e-6)
    swapped = net.query(z.flip(0), 403, 512, 7, 13)
    for v, w in zip(swapped, net.query(z, 403, 512, 7, 13), strict=True):
        assert torch.equal(v, w.flip(0))


def test_roll_block_and_time():
    days = np.array([12, 15, 16])
    trade, regime = trading_calendar(
        np.array([12 * 1440 + 1260, 13 * 1440 + 12, 15 * 1440 + 540, 15 * 1440 + 1260]),
        days,
        np.array([1, 1, 2]),
    )
    assert trade.tolist() == [15, 15, 15, 16] and regime.tolist() == [1, 1, 1, 2]
    bars, runs = synthetic()
    runs.append(["ignore", "X", 1, "final", 0, 512])
    bank = data.pools(runs)
    for j in range(10):
        rows = data.draw(bank, runs, j, np.random.default_rng(j))
        assert len(rows) == 32 and len(set(rows[:, 1])) == 32
        assert sorted(np.unique(rows[:, 0], return_counts=True)[1]) == [10, 11, 11]
        for per, i, local, addr in rows:
            assert runs[i][2:4] == [per, "train"] and addr == runs[i][4] + local and 0 <= local <= 28


def test_pairing_and_resume(monkeypatch, tmp_path):
    bars, runs = synthetic()
    assert train.lr(256) == CFG["lr"] and train.lr(4096) == pytest.approx(0.1 * CFG["lr"])
    monkeypatch.setitem(CFG, "steps", 38)
    items, prefix, stats = data.schedule(runs, bars, False)
    assert stats["digest"] == data.schedule(runs, bars, False)[2]["digest"]
    for q in items:
        assert 71 <= q.end - q.start <= 133 and q.lag not in (7, 13)
        assert len(q.pairs) > 0 and len(q.pairs) % 2 == 0
        for i, j, k, left, right in q.pairs:
            assert q.rows[i, 0] == q.rows[j, 0] == q.rows[k, 0]
            assert (q.signs[i] * q.signs[j] == [left, right]).all()
            assert (q.signs[k] == -q.signs[j]).all()
            assert bars["m"][q.rows[i, 3]] > max(bars["m"][q.rows[h, 3] + 511] for h in (j, k))
    for seed in CFG["seeds"]:
        pair = train.Pair(seed, DEV)
        assert (
            pair.initial
            == train.digest(pair.models[1].state_dict())
            == train.digest(pair.models[0].state_dict())
        )
        first = pair.update(bars, items[0], True)
        assert first["terms"][0] == first["terms"][1]
        row = pair.update(bars, items[1], True)
        assert row["child_grad"][0] == 0 and row["child_grad"][1] > 0
        dest = tmp_path / str(seed)
        pair.checkpoint(dest, "a", items, prefix)
        again = train.Pair(seed, DEV)
        with pytest.raises(ValueError):
            again.restore(dest, "b", items, prefix)
        with pytest.raises(ValueError):
            again.restore(dest, "a", items[::-1], prefix)
        again.restore(dest, "a", items, prefix)
        for j in (2, 3):
            assert again.update(bars, items[j], True) == pair.update(bars, items[j], True)
        for a, b in zip(again.models, pair.models, strict=True):
            assert train.digest(a.state_dict()) == train.digest(b.state_dict())
        assert pair.chain == prefix[4]
        assert train.digest(pair.models[0].state_dict()) != train.digest(pair.models[1].state_dict())
        (dest / "step-2.pt").write_bytes(b"corrupt")
        with pytest.raises(ValueError):
            again.restore(dest, "a", items, prefix)


def test_mask_and_rank():
    signs = torch.tensor([[1, 0], [1, -1], [-1, 1]])
    sizes = torch.ones(3, 2)
    a = torch.tensor([[10.0, -5], [10, -5], [-2, 4]], requires_grad=True)
    pairs = torch.tensor([[0, 1, 2, 1, 1]])
    t = model.losses((a, sizes.log1p()), (signs, sizes, pairs), 72, 4)
    assert t[1] == 0
    g = torch.autograd.grad(t[0], a, retain_graph=True)[0]
    assert g[0, 1] == 0
    rank = torch.autograd.grad(t[2], a)[0]
    assert rank[:, 0].abs().min() > 0
    wrong = model.losses((a, sizes.log1p()), (signs, sizes, pairs[:, [0, 2, 1, 3, 4]]), 72, 4)
    assert t[2] < wrong[2]
