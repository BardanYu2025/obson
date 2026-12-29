import numpy as np
import pytest
import torch
from src import batch, train
from src.frozen import fingerprint
from src.identity import CFG
from src.questions import Boards
from src.train import HEADS, fit, initial, optimizer, predict, replay, step


def rows(n, d):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, d, generator=g), torch.randint(
        -1, 2, (n, 192), generator=g, dtype=torch.int8
    )


def test_paired_equals_standalone():
    x, y = rows(48, 17)
    output, curves = fit(x, y, 873)
    assert sorted(curves) == [32, 96, 192, 384]
    for k in HEADS:
        p, opt = optimizer(initial(17, 873), "cpu")
        u = x - x.mean(0)
        u = u / u.square().mean().sqrt()
        for _ in range(384):
            step(p, opt, u, (y + 1) * 0.5, k, False)
        assert fingerprint(p) == fingerprint(output["final"][k])
        assert fingerprint(opt.state_dict()) == fingerprint(output["optim"][k])
    assert fingerprint(output["final"]["mean"]) != fingerprint(output["final"]["min"])


def test_production_width_and_budget(tmp_path):
    x, y = rows(24, 4093)
    obj, _ = fit(x, y, 874, [1, 2])
    assert sum(v.numel() for v in obj["final"]["min"]) == 1572096
    obj["identity"] = "synthetic"
    before = fingerprint(obj)
    train.attest(obj, x, y, "cpu")
    assert (
        fingerprint({k: v for k, v in obj.items() if k not in ("witness", "next")})
        == before
    )
    train.store(tmp_path / "p", obj)
    assert replay(tmp_path / "p", "cpu") == "synthetic"


def test_development_cannot_fit_or_select(tmp_path, monkeypatch):
    monkeypatch.setitem(CFG, "curve", [1, 2])
    monkeypatch.setitem(CFG, "epochs", 2)
    x, y = rows(24, 14)
    test, t = rows(36, 14)
    parts = torch.randn(24, 72)

    def run(job, change):
        ids = np.arange(len(test))
        tags = dict(seen=ids % 2 == 0, held=ids % 2 != 0)
        key = batch.bind("full", np.arange(len(y)), y, 873, "pilot", "original")
        key["init"] = fingerprint(initial(14, 873))
        a = batch.run_fit(
            job,
            key,
            x,
            y,
            parts,
            test * change,
            Boards(y.numpy()),
            Boards(t.numpy() * change),
            tags,
        )
        assert a == batch.certified(job, key)
        return torch.load(job / "state.pt", weights_only=True), a

    a, first = run(tmp_path / "a", 1)
    b, second = run(tmp_path / "b", -1)
    assert fingerprint(a) == fingerprint(b)
    assert first["curves"] != second["curves"]
    torch.testing.assert_close(a["moments"][0], x.mean(0))
    with pytest.raises(ValueError):
        batch.certified(tmp_path / "a", {})
    (tmp_path / "a" / "scores.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError):
        run(tmp_path / "a", 1)


def test_order_and_budget_guard():
    curve = {str(i): {k: {} for k in HEADS} for i in CFG["curve"]}
    r = {
        name: [
            dict(
                identity=dict(representation=name, init="ok", job=i, targets="labels"),
                curves=curve,
            )
            for i in range(7)
        ]
        for name in CFG["representations"]
    }
    assert len(batch.fairness(r)) == 7
    r["raw"][5]["identity"]["targets"] = "wrong"
    with pytest.raises(AssertionError):
        batch.fairness(r)
    with pytest.raises(AssertionError):
        fit(torch.randn(3, 5, requires_grad=True), torch.ones(3, 192), 873, [1])
    with pytest.raises(ValueError):
        fit(torch.ones(3, 5), torch.ones(3, 192), 873, [1])


def test_prediction_independent_of_other_rows():
    x, y = rows(36, 14)
    obj, _ = fit(x, y, 873, [4])
    for k, p in obj["final"].items():
        old = predict(p, obj["moments"], x, k)
        more = x.clone()
        more[1:] += 1e6
        torch.testing.assert_close(
            predict(p, obj["moments"], more, k)[0], old[0], rtol=0, atol=0
        )
