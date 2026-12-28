"""The paired schedules, diagnostic labels and joins are exercised on fake prices only."""

from copy import deepcopy
import csv
import xml.etree.ElementTree as ET
import numpy as np
import pytest
import torch
from src import cli, diagnostics as dg, evaluate as ev, train, writer
from src.data import Windows, reader_panels
from src.identity import CFG, read, save
from src.questions import retrieval


def synthetic(n, seed, read_set=False):
    g = np.random.default_rng(seed)
    group = np.array(["a", "rb", "c", "v"] if read_set else ["a", "rb", "AP", "SR"])[
        np.arange(n) % 4
    ]
    start = np.arange(n) * 1300 + seed * 1000000
    close = g.integers(-2, 3, (n, 512)).cumsum(1) + 500
    prices = np.stack(
        [
            close,
            close + g.integers(1, 6, close.shape),
            close - g.integers(1, 6, close.shape),
            close,
        ],
        -1,
    )
    return Windows(group, start, start + 511, prices.astype(float), np.ones(n))


def test_complete_official_step_counts_and_fairness(tmp_path):
    # Actual lengths. No market input, no real model or MPS/CUDA.
    data = torch.randn(48, 9, generator=torch.Generator().manual_seed(5))
    y = torch.sin(data.double())
    y -= y.mean(0)
    rows = {}
    for s in ("long", "short"):
        rows[s] = {}
        for arm in CFG["write"]:
            if s == "short" and arm == "fixed":
                rows[s][arm] = rows["long"][arm]
                continue
            rows[s][arm] = train.fit(
                tmp_path / s / arm,
                "m",
                data if arm != "raw_trained" else data**2,
                y,
                873,
                arm,
                schedule=s,
            )
    train.paired_runs(rows["short"], rows["long"])
    assert sum(r["adam_steps"] for d in rows.values() for r in d.values()) == 1440
    for s in ("long", "short"):
        for arm, r in rows[s].items():
            folder = tmp_path / ("long" if arm == "fixed" else s) / arm
            state, _ = train.exported(folder, "cpu")
            values = state["optimizer"]["state"].values()
            assert ({int(v["step"]) for v in values} if values else {0}) == {
                r["adam_steps"]
            }
            expected = (
                [0]
                if arm == "fixed"
                else CFG["curve" if s == "long" else "short_curve"]
            )
            for step in expected:
                train.read_snapshot(folder / f"axis-{step}.pt", r, step)
            assert r["history"][0]["lr"] == CFG["lr"]
    assert rows["short"]["trained"]["history"][95]["lr"] == CFG["min_lr"]
    assert rows["long"]["trained"]["history"][95]["lr"] > CFG["min_lr"]
    assert rows["long"]["trained"]["history"][-1]["lr"] == CFG["min_lr"]
    with pytest.raises(AssertionError):
        other = deepcopy(rows["short"])
        other["raw_trained"]["rows"] = "wrong"
        train.paired_runs(other, rows["long"])
    with pytest.raises(AssertionError):
        other = deepcopy(rows["long"])
        other["raw_trained"]["rows"] = other["trained"]["rows"]
        train.fair(other)
    with pytest.raises(ValueError):
        train.read_snapshot(
            tmp_path / "long/trained/axis-96.pt", rows["short"]["trained"], 96
        )
    with pytest.raises(AssertionError):
        train.fit(
            tmp_path / "long/trained", "m", data, y, 873, "trained", schedule="short"
        )


def test_actual_record_width_and_price_source():
    w = synthetic(12, 2)
    rng = np.random.default_rng(89)
    fake = rng.normal(size=(len(w), 4096)).astype("f4")
    x, raw, _ = train.prepare(w, fake, "cpu")
    fake[:, 3:] += 1
    _, again, _ = train.prepare(w, fake, "cpu")
    assert torch.equal(raw, again) and not torch.equal(raw, x)
    assert raw.shape == (12, 4093) and not raw[:, 2048:].any()


def test_no_destination_label_fit(monkeypatch):
    monkeypatch.setitem(CFG, "training_spans", [2, 4, 8])
    g = torch.Generator().manual_seed(75)
    q = torch.randn(72, 8, 4, dtype=torch.double, generator=g)
    x = torch.randn(72, 11, dtype=torch.double, generator=g)
    y, stats = writer.teaching(q[:44], CFG["training_spans"])
    t, _ = writer.teaching(q[44:], CFG["training_spans"], stats)
    another, _ = writer.teaching(
        torch.cat((q[44:48], 900 * q[48:])), CFG["training_spans"], stats
    )
    torch.testing.assert_close(t[:4], another[:4])
    groups = dict(all=np.ones(28, bool))
    for arm in ["trained", "shuffled"]:
        ids = writer.assignment(44, 78, arm)
        result, r = dg.taught_scores(x[:44], x[44:], y, t, ids, groups)
        changed, b = dg.taught_scores(x[:44], x[44:], y, another, ids, groups)
        assert result["training"] == changed["training"]
        np.testing.assert_array_equal(r[:4], b[:4])
        mu = x[:44].mean(0)
        c = x[:44] - mu
        coef = torch.linalg.solve(
            c.T @ c + 44 * CFG["ridge"] * torch.eye(11, dtype=x.dtype),
            c.T @ (y - y.mean(0))[ids],
        )
        err = ((x[44:] - mu) @ coef + y.mean(0) - t).square().sum(1)
        np.testing.assert_allclose(r.sum(1), err.numpy(), rtol=1e-11)
        assert np.isclose(result["new_windows"]["all"]["error"], err.mean().item())


def test_nested_selection_uses_addresses_only(monkeypatch):
    w = synthetic(120, 3, True)
    monkeypatch.setitem(CFG, "read_sizes", [36, 80, 120])
    # An almost empty quarter cannot contribute at the requested fraction.
    with pytest.raises(AssertionError):
        reader_panels(w)
    w.end[:] = np.arange(len(w)) * 600 + 512
    w.start[:] = w.end - 511
    panels, proof = reader_panels(w)
    assert len(panels) == 3
    w.price[:] = np.nan
    assert reader_panels(w)[1] == proof
    for draw, samples in panels.items():
        assert set(samples["36"]) < set(samples["80"])
        assert proof[draw]["36"]["min"] > 0 and proof[draw]["36"]["products"] == 4
    w.product[0] = "AP"
    with pytest.raises(AssertionError):
        reader_panels(w)


def test_paired_formal_and_curves(tmp_path, monkeypatch):
    # Stand-in 32-dimensional bank; only the price backbone, original price gates and
    # child process are stubbed. Writer, probes, matching, plots and scheduling are real.
    for k, v in dict(
        epochs=4,
        short_epochs=2,
        every=2,
        curve=[0, 2, 4],
        short_curve=[0, 2],
        bootstrap=25,
        read_sizes=[36, 64, 96],
    ).items():
        monkeypatch.setitem(CFG, k, v)
    data = dict(
        write=synthetic(136, 1, True),
        read=synthetic(96, 3, True),
        dev=synthetic(84, 6),
        transfer=synthetic(76, 2),
    )

    class Panel:
        def get(self, key):
            return data[key]

    class Fake(torch.nn.Linear):
        pass

    net = Fake(1, 1)

    def bank(q):
        feat = np.diff(q[:, ::15, 3], axis=1)[:, :32]
        return np.column_stack(
            [np.full(len(q), 512), q[:, 0, 0], np.ones(len(q)), feat]
        ).astype("f4")

    base = tmp_path / "pilot/873-A"
    base.mkdir(parents=True)
    fake = bank(data["write"].price)
    np.save(base / "write.npy", fake)
    save(tmp_path / "plan.json", dict(example=True))
    save(tmp_path / "configs/read_panels.json", reader_panels(data["read"])[1])
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "cached", lambda folder, name, net, w, key: bank(w.price))
    monkeypatch.setattr(cli, "require_disk", lambda *_: None)
    monkeypatch.setattr(cli, "proof", lambda *_: None)
    replays = []
    monkeypatch.setattr(cli, "new_process", lambda f: replays.append(f.parent.name))
    monkeypatch.setattr(cli, "prepare_signals", lambda *_: (0, {}))
    monkeypatch.setattr(cli, "guards", lambda *_: {})
    monkeypatch.setattr(ev, "encode", lambda net, q: bank(q))
    monkeypatch.setattr(dg, "original_prices", lambda *_: None)
    monkeypatch.setattr(dg, "price_trace", lambda *_: {})
    from src import prices

    monkeypatch.setattr(prices, "encode", lambda net, q: bank(q))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_: 1)
    monkeypatch.setattr(cli, "original_prices", lambda *_: None)
    proof = cli.pilot(tmp_path, "873-A", {}, net, {}, Panel(), "k")
    assert replays.pop() == "873-A"
    assert set(proof["trial"]) == set(CFG["write"])
    assert proof["adam_updates"] == 18
    assert set(proof["solve_by_size_sec"]) == {"36", "64", "96", "terminal"}
    z = cli.formal(tmp_path, "873-A", {}, net, {}, Panel(), "k", proof)
    assert replays == ["long", "short"]
    assert z["primary"] == "long" and z["verdict"] == z["schedules"]["long"]["verdict"]
    folder = tmp_path / "formal/873-A"
    ET.parse(folder / "curves.svg")
    points = read(folder / "curves.json")
    assert set(points["static"]) == {"original", "rotation", "raw", "fixed"}
    for mode, step in (("short", "2"), ("long", "4")):
        final = read(folder / mode / "relations.json")
        for name, series in points[mode].items():
            end = series[step]
            assert abs(series["0"]["geometry"]["record_relative_to_start"]) < 1e-12
            for sub in ("all", "seen", "held"):
                assert len(end["same"]["new_windows"][sub]["six"]) == 6
                for metric in ("four", "balanced", "background_error"):
                    assert end["transfer"][sub][metric] == pytest.approx(
                        final[name][sub][metric], abs=1e-8
                    )
            assert set(end["transfer"]["read_n"]) == {"36", "64", "96"}
            assert end["optimizer_before_update"]["step_after"] == int(step)
    with (folder / "curves.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 4 * 3 * (2 + 3)
        for r in rows:
            assert bool(r["objective"]) == (r["group"] == "all")
            assert bool(r["lr"]) == (
                r["group"] == "all" and int(r["actual_adam_steps"]) > 0
            )
    assert read(folder / "fairness.json")["checked"]
    assert set(points["contrasts"]["trained"]) == {
        "schedule_equal_steps",
        "continuation",
        "final_interval",
    }


def test_conditioned_and_plain_retrieval_match_by_span(monkeypatch):
    import src.questions as qu

    w = synthetic(4, 8)
    monkeypatch.setattr(qu, "triples", lambda w: np.array([[0, 1, 2]]))
    a = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    opposite = a[[0, 2, 1, 3]]
    truth = {
        f"span{n}": torch.from_numpy(a if i % 2 == 0 else opposite)
        for kind in ("training_spans", "transfer_spans")
        for i, n in enumerate(CFG[kind])
    }
    result = retrieval(w, a, truth, {k: v.numpy() for k, v in truth.items()})[
        "unseen_all"
    ]
    assert result["conditional"] == 1 and result["raw_cosine"] == 0
    assert [s["raw_cosine"] for s in result["per_range"].values()] == [1, 0, 1]


def test_full_width_price_trace_and_wick():
    from src.model import Model
    from src.prices import encode, original_prices

    torch.manual_seed(1289)
    net = Model().eval().requires_grad_(False)
    w = synthetic(2, 5)
    z = encode(net, w.price)
    v = np.repeat(w.price[:1, None], 4, axis=1)
    v[:, [1, 3], 12, 1] += 1
    v[:, [2, 3], 268, 1] += 1
    r = encode(net, v.reshape(-1, 512, 4))
    signal = {
        "probe": (
            r,
            original_prices(net, r).reshape(v.shape),
            np.array([0]),
            12,
            1,
            v,
            w.tick[:1],
        )
    }
    mats = [
        (torch.eye(4093, dtype=torch.double), torch.zeros(4093, dtype=torch.double))
    ] * 2
    with torch.no_grad():
        p = (*writer.standardize(torch.from_numpy(z[:, 3:])), mats)
        check = dg.price_trace(
            net, {"trace": (w, z, original_prices(net, z))}, signal, p
        )
    assert check["signal_cells"]["probe"]["n"] == 1
    assert np.isfinite(check["worst_wick_ticks"])
    assert check["price"]["reloaded"]["n"] == 2
    assert check["price"]["relative"] < 1e-5
