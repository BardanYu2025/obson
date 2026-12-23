import pytest
import torch
from src import cli
from src.net import allocation
from src.identity import CFG
from src.comparison import blocked, contrast, conclude
from src.train import start, advance, calibration


def test_three_axes():
    n = 512
    t = torch.arange(n)
    lag = t[:, None] - t
    a = allocation(t, t, n, "original").double()
    b = allocation(t, t, n, "distance").double()
    for v in (a, b):
        assert float(v.sum()) == pytest.approx(1)
        assert (v[lag < 0] == 0).all() and (v[lag >= 0] > 0).all()
    assert float(a[lag >= 448].sum()) == pytest.approx(0.0082820166)
    assert float(b[lag >= 448].sum()) == pytest.approx(0.0471880111)
    assert (b + 1e-10 >= 2 * a / 3).all()
    # Symmetric under any permutation of i, lag and unused tail.
    x, y = torch.tril_indices(n, n)
    torch.testing.assert_close(b[x, y], b[x, x - y])
    torch.testing.assert_close(b[x, y], b[n - 1 - y, n - 1 - x])
    pure = 3 * b - 2 * a
    for i in range(n):
        assert float(pure.diagonal(offset=-i).sum()) == pytest.approx(1 / n, abs=1e-8)
    with pytest.raises(ValueError):
        allocation(t, t, n, "typo")


def test_pairing_allows_only_price_gradient_to_change(monkeypatch):
    import src.train as train

    dev = torch.device("cpu")
    for k, v in dict(n=8, width=12, dimension=48).items():
        monkeypatch.setitem(CFG, k, v)
    u = torch.arange(32).reshape(4, 8).double().sin() + 100
    x = torch.stack((u, u + 1, u - 1, u), -1)
    monkeypatch.setattr(train, "batch", lambda *args: x)
    scale, records = calibration(
        None, None, {s: None for s in CFG["seeds"]}, 5.0, dev, 4
    )
    assert len(records) == 12 and scale > 0
    for a, b in zip(records[::2], records[1::2]):
        assert (a["seed"], a["step"]) == (b["seed"], b["step"])
        assert a["encoder"][1] == b["encoder"][1]
    for seed in CFG["seeds"]:
        m, o = start(seed, dev)
        f, h = start(seed, dev)
        assert cli.fingerprint(m) == cli.fingerprint(f)
        a = advance(m, o, x, 5.0, 4, scale, 1, 40, True, "original")
        b = advance(f, h, x, 5.0, 4, scale, 1, 40, True, "distance")
        assert a["lr"] == b["lr"] and a["length"] == b["length"]
        assert a["price"] != b["price"] and cli.fingerprint(m) != cli.fingerprint(f)
        assert 0 < b["audit"]["distance_gradients"]["old64"]["fraction"] <= 1


def test_contrast_and_stopping():
    rows = [(i, 0, 0, i // 3) for i in range(81)]

    def case(arm, hit):
        t = dict(recall=0.90, false_or_missing=0.07)
        score = dict(
            near64={"joint": 0.95},
            joint=0.92,
            length=1.0,
            turns=dict(all=t, one_tick=t, flat=t),
        )
        return dict(
            seed=381,
            steps=39681,
            arm=arm,
            scores={"prefix-512": dict(model=score)},
            earliest_at_last=[hit] * 81,
            prefix_census=dict(
                oldest_questions_per_window=2080,
                oldest_by_window=[int(hit * 2080)] * 81,
            ),
            interventions={
                f"prefix-512-{k}": {"all_rate": 0.55} for k in ("upper", "lower")
            },
            decision=dict(
                wick_support=True, by_view={"prefix-512": dict(adequate=True)}
            ),
        )

    a, b = case("original", 0.24), case("distance", 0.31)

    def outcome():
        p = contrast(rows, a, b)
        return conclude(dict.fromkeys(map(str, CFG["seeds"]), p))

    assert outcome() == "distance_helped"
    b["scores"]["prefix-512"]["model"]["turns"]["all"]["false_or_missing"] = 0.11
    assert outcome() == "tradeoff"
    b["earliest_at_last"] = [0.25] * 81
    assert outcome() == "no_consistent_gain"
    b["decision"]["wick_support"] = False
    assert outcome() == "insufficient_support"
    with pytest.raises(ValueError):
        conclude({})
    with pytest.raises(ValueError):
        contrast(rows, b, a)
    with pytest.raises(ValueError):
        blocked(rows, [0], [1])
    # Equalize time blocks even when different numbers of parents are present.
    p = blocked(rows[:4], [0, 0, 0, 1], [1, 1, 1, 0])
    assert p["gain"] == 0 and p["blocks"] == [0, 1]


def test_tuner_only_uses_time_and_memory(monkeypatch):
    calls = []

    def trial(x, unit, c, device):
        calls.append(c)
        if c == 128:
            raise torch.cuda.OutOfMemoryError()
        return dict(chunk=c, median={16: 2, 32: 1, 64: 3}[c], peak=9)

    monkeypatch.setattr(cli, "trial_size", trial)
    monkeypatch.setattr(cli, "batch", lambda *x: None)
    ranked, _ = cli.tune(
        dict(source=dict(cap=10 * cli.GIB), unit=1.0), None, None, {381: None}, "cpu"
    )
    assert calls == [16, 32, 64, 128] and ranked == [32, 16, 64, 8, 4]
    assert cli.choose(12, 5000)[0] == 39681
    assert cli.milestones(39681) == [
        4961,
        8192,
        9921,
        14881,
        19841,
        24801,
        29761,
        34721,
        39681,
    ]
