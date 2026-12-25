"""Use synthetic prices and an explicit identity reader to exercise the scoring path."""

import numpy as np
import pytest
from src import readout, price, evaluate
from src.metrics import measure
from src.identity import save, read, CFG
from src.questions import choose, variant, facts
from src.preflight import approved
from src.storage import package
from src.price import wick_counts


def windows(n):
    rng = np.random.default_rng(122)
    c = 1000.0 + rng.integers(-20, 20, (n, 512, 1)).cumsum(1) / 100
    q = np.concatenate([c, c + 1, c - 1, c], 2)
    for j in (1, 62):
        a = q[:, 8 * j : 8 * j + 8]
        m = rng.integers(1, 3, n)
        a[np.arange(n), m, 1] += 2.0
        a[:, 4, 2] -= 2.0
    return q


def test_four_way():
    q = windows(64)
    for fixed in (True, False):
        ix, a = choose(q, fixed)
        x = q[ix]
        y = np.stack([variant(x, a, i) for i in range(4)])
        assert np.array_equal(y[0] - y[1], y[2] - y[3])
        assert (np.stack([facts(z, a).prod(1) for z in y]).sum(0) == 0).all()
        np.testing.assert_array_equal(
            y[:, :, :, 3], np.broadcast_to(x[:, :, 3], y[:, :, :, 3].shape)
        )


def test_ridge_fourway(tmp_path, monkeypatch):
    q = windows(80)
    other = windows(84)

    def clean(net, x):
        return dict(model=x, state=np.pad(x.reshape(len(x), -1), [(0, 0), (3, 0)]))

    monkeypatch.setattr(readout, "panel", clean)
    cal = q, readout.inputs(None, None, q)[0]
    r = readout.paired_order(
        None, None, cal, other, np.arange(len(other)) % 20, True, tmp_path
    )
    assert not r["eligible"] and not r["passes"] and r["locations_all"] == 1.0
    assert all(u["all_four"] == 0 for u in r["scores"].values())
    save(tmp_path / "result.json", r)
    assert read(tmp_path / "result.json") == r


def test_metrics_and_interventions(tmp_path, monkeypatch):
    q = windows(8)
    q[:, :, 3] = np.tile([995.0, 1000.0, 1000.0, 999.0], 128)
    x = q.copy()
    x[:, 0, 1] += 1.0
    z = np.ones((len(x), 2))
    ok = wick_counts(
        q, z, x, z, np.ones(len(x), bool), np.zeros(len(x), int), 1, np.ones(len(x))
    )
    assert ok[:, 1].all()
    x[:, 1, 0] += 0.5
    bad = wick_counts(
        q, z, x, z, np.ones(len(x), bool), np.zeros(len(x), int), 1, np.ones(len(x))
    )
    assert not bad[:, 1].any()
    m, _, _ = measure(q, q, np.full(len(q), 512), np.ones(len(q)), True)
    assert m["joint"] == m["far"] == m["half_tick"] == 1.0
    assert m["turns"]["all"]["recall"] == 1 and m["turns"]["flat"]["false"] == 0

    def identity(net, x):
        return dict(model=x, state=x.reshape(len(x), -1))

    monkeypatch.setattr(price, "read_batch", identity)
    r = price.interventions(None, q[:, :16], np.ones(len(q)))
    assert all(w["worst_rate"] == 1 and w["min_count"] == len(q) for w in r.values())


def test_paired_early_and_late():
    a = np.ones((44, 3))
    b = a * 0.78
    t = np.repeat(np.arange(22), 2)
    assert evaluate.paired_error(a, b, t)["passes"]
    b[:, -1] = 1.06
    assert not evaluate.paired_error(a, b, t)["passes"]
    b[:, -1] = 0.8
    b[:2, 0] = 5.0
    r = evaluate.paired_error(a, b, t)
    assert not r["passes"] and r["interval"][0] < 0
    assert not evaluate.paired_error(a, a, t)["passes"]


def test_plan_and_files(tmp_path):
    from src.identity import stamp, check

    f = tmp_path / "plan.json"
    save(tmp_path / "incident.json", dict(passed=True))
    p = dict(
        ident={"a": 1},
        incident=stamp(tmp_path / "incident.json"),
        orders="q",
        seeds=CFG["seeds"],
        arms=CFG["arms"],
        steps=CFG["steps"],
        budget=4096,
        starts={},
    )
    for seed in CFG["seeds"]:
        path = tmp_path / f"start-{seed}.pt"
        path.write_bytes(b"example")
        p["starts"][str(seed)] = {"stamp": stamp(path)}
    save(f, p)
    save(tmp_path / "plan-receipt.json", stamp(f))
    assert approved(tmp_path, p["ident"], "q") == p
    with pytest.raises(AssertionError):
        approved(tmp_path, p["ident"], "changed")
    bundle = tmp_path / "test.tar.gz"
    check(bundle, package(bundle, {"plan": f}))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        approved(tmp_path, p["ident"], "q")


def test_paired_terminal_summary(tmp_path, monkeypatch):
    # Keep the real reports, protections and resampling, with an identity price fixture.
    from types import SimpleNamespace

    n = 64
    x = windows(n)
    for i in range(n):
        x[i, 10 if i % 2 else 30, 1] = 1050.0
        x[i, 30 if i % 2 else 10, 2] = 960.0
        x[i, 255, 3] = x[i, 0, 0] + (1 if i % 4 >= 2 else -1) * 0.1
        x[i, 255, 1] = 1005.0
        x[i, 255, 2] = 995.0
    rows = [[str(i % 32), "c", i, i % 22, 512, 1] for i in range(n)]
    data = SimpleNamespace(
        core=rows,
        full={
            (s, k): rows for k in CFG["periods"] for s in ("calibration", "development")
        },
        short={("development", k): [] for k in CFG["periods"]},
        support={k: dict(products=32, effective=21.0) for k in ("tick", "full")},
        arrays=lambda r: (x, np.full(len(r), 0.01)),
    )

    def identity(net, z):
        state = np.pad(z.reshape(len(z), -1), [(0, 0), (3, 0)])
        state[:, 0] = z.shape[1]
        return dict(model=z, state=state)

    for obj in [price, readout, evaluate]:
        monkeypatch.setattr(obj, "panel", identity)
    monkeypatch.setattr(price, "read_batch", identity)
    monkeypatch.setattr(
        price, "decode", lambda net, z: np.maximum(1, z[:, 3:].reshape(len(z), -1, 4))
    )
    monkeypatch.setattr(evaluate, "follow", lambda *a: dict())
    folders = [tmp_path / "A", tmp_path / "B"]
    for d in folders:
        evaluate.evaluate(None, None, data, d)
    u = evaluate.compare(*folders)
    assert not u["relative"] and not u["lost"]
    save(tmp_path / "comparison.json", u)
    np.savez(folders[1] / "native-1.npz", ids=np.zeros(n))
    with pytest.raises(AssertionError):
        evaluate.compare(*folders)
