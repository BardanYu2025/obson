"""Audits on independent synthetic prices, masks, readouts and recovery."""

from pathlib import Path

import pytest
from types import SimpleNamespace

import numpy as np
import torch

from src.common import HORIZONS, digest, identity, json_file, read_json
from src.dataset import Corpus, make_shard
from src.metrics import description_cases, history_evidence, paired_evaluation
from src.views import blank_stats, sample


def synthetic_corpus(path, sessions=1):
    groups = []
    for sid, date in enumerate(("2022-05-09", "2025-05-12")):
        starts = (
            np.datetime64(date + "T21:00", "m").astype(int) + np.arange(sessions) * 1440
        )
        t = (starts[:, None] + np.arange(330)).ravel()
        k = np.arange(len(t))
        close = 100 + np.sin(k * 0.091) + 0.5 * np.cos(k * 0.187)
        op = close + 0.007 * np.sin(k * 0.32)
        data = np.column_stack(
            (
                op,
                np.maximum(close, op) + 0.023,
                np.minimum(close, op) - 0.017,
                close,
                1 + k % 13,
                350 + k % 43,
                350 + (k + 1) % 43,
            )
        )
        days = np.unique(t // 1440)
        rec = {
            "id": sid,
            "product": "ag",
            "symbol": f"SHFE.ag{sid}",
            "contract": f"contract-{sid}",
        }
        found, _ = make_shard(
            path / f"s{sid:04d}", rec, t, data, t, days, np.ones(len(days))
        )
        groups.extend(found)
    json_file(path / "catalogue.json", {"groups": groups})
    return Corpus(path)


def test_constant_input_cannot_influence_out_of_sample_prediction():
    from src.frozen import standard, standardized_input

    train = np.array([[4, 0], [4, 1], [4, 2]], dtype=np.float32)
    mu, sd = standard(train)
    a = standardized_input(np.array([[4, 1], [100004, 1]]), mu, sd)
    np.testing.assert_array_equal(a, np.zeros((2, 2)))
    assert sd[0] == 0 and sd[1] > 0


def test_paired_frozen_and_joint_cases_with_missing_horizon(tmp_path, monkeypatch):
    import src.metrics as metrics

    c = synthetic_corpus(tmp_path)
    stats = blank_stats()
    model = SimpleNamespace(eval=lambda: None, train=lambda: None)
    rows = []

    def dummy(model, corpus, stats, sid, row, task, rng, h):
        if task == 2:
            return {"A_standardized_sq": [h + 1.0] * 6, "horizon_minutes": HORIZONS[h]}
        if task == 0:
            first = not any(x["task"] == 0 for x in rows)
            return {
                "R_terms": {"deployed": [1, 1]},
                "failed_price_queries": {"deployed": [0, 0]},
                "R_perp": None if first else 1.0,
                "failed_blocks": int(first),
            }
        return {}

    monkeypatch.setattr(metrics, "evaluate_endpoint", dummy)

    def check():
        rows.clear()
        out = paired_evaluation(model, c, stats, 2, 4, rows.append)
        target = [(HORIZONS[h], *pair) for h, pair in description_cases(c, 2, 4)]
        assert [
            (r["horizon_minutes"], r["source"], r["row"])
            for r in rows
            if r["task"] == 2
        ] == target
        assert out["Rperp"] is None and out["failed_blocks"] == 1
        return out

    assert check()["A_trained_mse"] == 2
    original = c.distribution

    def support(split, pool):
        if pool == 2:
            raise ValueError("synthetic missing horizon")
        return original(split, pool)

    monkeypatch.setattr(c, "distribution", support)
    out = check()
    assert out["A_trained_mse"] is None
    assert [r["n"] for r in out["A_by_minutes"].values()] == [4, 4, 0]


def test_price_geometry_shape_counts_and_packed_baseline(tmp_path):
    from src.frozen import read_linear
    from src.common import CAPS

    c = synthetic_corpus(tmp_path)
    stats = blank_stats()
    s = sample(c.shard(0), 300, stats)
    vals = s.target.copy()
    ix = np.flatnonzero((s.period == 0) & (s.age > 0) & (s.age <= 16))[0]
    vals[ix, 2] = np.nan
    rep = history_evidence(s, vals, s.target, stats)
    layer = rep["strata"]["0/1_16"]
    assert layer["shape_mae"][0] is None and layer["shape_failed"] == [1, 0, 0]
    assert layer["shape_support"] == [16] * 3
    # Keep addresses constant, change the sample's private truths after packing.
    packed = np.r_[s.facts.ravel().copy(), np.zeros(8)]
    has = packed[:160].reshape(32, 5)[:, 4] > 0
    assert has[28] and has[:28].any()
    width = len(packed)
    size = sum(CAPS) * 7
    fit = (np.zeros(width), np.ones(width), np.zeros((width, size)), np.zeros(size), 1)
    before = read_linear(s, packed, fit, stats, True)[0]
    landmark = np.flatnonzero(s.block == 28)[0]
    s.facts[:] = 0
    after = read_linear(s, packed, fit, stats, True)[0]
    np.testing.assert_equal(before, after)
    np.testing.assert_allclose(
        after[landmark, [2, 3, 4, 5]], packed[140:144], atol=1e-6
    )


def test_interrupted_export_cannot_satisfy_complete_marker(tmp_path, monkeypatch):
    from src import assets

    root = tmp_path / "release"
    folder = tmp_path / "run"
    dest = tmp_path / "downloads"
    json_file(root / "release.json", {"files": {}})
    monkeypatch.setattr(assets, "ROOT", root)
    json_file(folder / "failure.json", {"synthetic": "interruption"})
    partial = assets.stage_export(folder, dest, "complete.json")
    json_file(folder / "complete.json", {"step": 3})
    final = assets.stage_export(folder, dest, "complete.json")
    assert partial["file"] != final["file"] and final["completion_sha256"] == digest(
        folder / "complete.json"
    )
    assert assets.stage_export(folder, dest, "complete.json") == final
    restored = assets.restore_package(Path(final["file"]), tmp_path / "restore")
    assert read_json(restored / "run/complete.json") == {"step": 3}
    Path(final["file"]).write_bytes(b"broken archive")
    repaired = assets.stage_export(folder, dest, "complete.json")
    assert (
        repaired["file"] != final["file"]
        and repaired["completion_sha256"] == final["completion_sha256"]
    )
    assert (
        assets.verify_package(Path(repaired["file"]))["verified_sha256"]
        == repaired["verified_sha256"]
    )


def test_full_width_full_window_causal_encoder_and_three_gradients(tmp_path):
    from src.model import StateModel
    from src.objective import example_loss
    from src.views import spans_for_mask

    stats = blank_stats()
    c = synthetic_corpus(tmp_path, 17)
    sh = c.shard(0)
    end = len(sh.time) - 15
    s = sample(sh, end, stats)
    assert [int((s.period == p).sum()) for p in range(4)] == [256, 128, 64, 64]
    clean_embedding = None
    for arm in ("P2", "P3"):
        torch.manual_seed(913)
        m = StateModel(arm, stats)
        with torch.no_grad():
            state = m.encode(s)
            if arm == "P2":
                clean_embedding = state[:, :608].clone()
            else:
                torch.testing.assert_close(
                    clean_embedding, state[:, 160:], rtol=0, atol=0
                )
            assert state.shape == (1, 768) and state.element_size() == 4
        for task in (0, 1, 2):
            m.zero_grad(set_to_none=True)
            rng = np.random.default_rng([931, task])
            view = (
                sample(sh, end, stats, spans_for_mask(sh, end, rng)) if task == 1 else s
            )
            loss, _ = example_loss(m, view, task, rng, 1)
            loss.backward()
            for module, active in (
                (m.encoder, True),
                (m.history, task != 2),
                (m.describe, task == 2),
            ):
                grads = [p.grad for p in module.parameters() if p.grad is not None]
                assert bool(grads) == active
                if active:
                    assert all(torch.isfinite(g).all() for g in grads)
                    assert any(torch.count_nonzero(g) > 0 for g in grads)
        del m, loss


@pytest.mark.parametrize("mode", ["scoped", "research", "conditional"])
def test_all_frozen_heads_controls_panel_and_restore(tmp_path, monkeypatch, mode):
    research = mode != "scoped"
    from src import assets, frozen
    from src.model import StateModel

    cache = tmp_path / "cache"
    cache.mkdir()
    corpus = synthetic_corpus(cache)
    stats = blank_stats()
    release = {"commit": "synthetic", "release_sha256": "synthetic"}
    root = tmp_path / "experiment"
    json_file(root / "release.json", {"files": {}})
    monkeypatch.setattr(assets, "ROOT", root)
    # All fitting, feature extraction, scoring and serialization run normally.
    # Only device, parameter width, PCA rank and fixture population are reduced.
    card = {
        "updates": 1,
        "frozen_gpu_hours": 2,
        "frozen_disk_gib": 2,
        "frozen_train_endpoints": 30,
        "validation_endpoints": 4,
        "description_updates": 2,
    }
    json_file(cache / "scales.json", {"scope": "synthetic"})
    if research:
        from src.selection import build_design

        fixture_design = build_design(
            corpus, stats, card["validation_endpoints"], frozen.PROTOCOL
        )
        monkeypatch.setattr(frozen, "load_design", lambda: fixture_design)
        card["study_kind"] = "source_unit_research"
        card["scales"] = digest(cache / "scales.json")
    design = identity(card)
    monkeypatch.setattr(frozen, "device_setup", lambda: "cpu")
    monkeypatch.setattr(frozen, "ready_data", lambda path: (corpus, stats))
    monkeypatch.setattr(frozen, "lock_study", lambda *args: card)
    principal = frozen.principal
    monkeypatch.setattr(frozen, "principal", lambda x: principal(x, 8))

    def model(arm, stats, seed, device):
        torch.manual_seed(seed)
        return StateModel(
            arm, stats, width=168, heads=3, layers=1, ffn=48, film_width=16
        ).to(device)

    monkeypatch.setattr(frozen, "new_model", model)
    from src.metrics import direction

    panel = [
        {
            "source": 1,
            "row": r,
            "truth": direction(np.log(corpus.shard(1).bars[0]["v"][r - 64 : r + 1, 3])),
        }
        for r in (100, 170, 240)
    ]
    monkeypatch.setattr(frozen, "panel_rows", lambda c: panel)
    import src.panel as direction_panel
    from src import run

    monkeypatch.setattr(direction_panel, "panel_rows", lambda c: panel)
    monkeypatch.setattr(run, "device_setup", lambda: "cpu")
    monkeypatch.setattr(run, "ready_data", lambda path: (corpus, stats))
    monkeypatch.setattr(run, "new_model", model)
    for key in frozen.NEURAL:
        arm, seed = key.split("-")
        run = identity([design, arm, int(seed)])
        folder = cache / "runs" / f"{key}-{run[:12]}"
        m = model(arm, stats, int(seed), "cpu")
        assets.save_checkpoint(folder, m, torch.optim.Adam(m.parameters()), 1, [], run)
        json_file(
            folder / "run.json",
            {
                "run": run,
                "arm": arm,
                "seed": int(seed),
                "release": release,
                "study": card,
            },
        )
        json_file(folder / "completed.json", {"step": 1})
    if mode == "conditional":
        # The synthetic market occupies one week. Exercise the positive dispatch
        # separately from the numerical trigger tests, with the real four probes.
        compare = frozen.compare

        def trigger(*args):
            result = compare(*args)
            result["conditional_direct_heads"] = True
            return result

        monkeypatch.setattr(frozen, "compare", trigger)
        monkeypatch.setitem(
            frozen.PROTOCOL["comparison"]["conditional_direct_head"], "steps", 2
        )
    out = frozen.run_frozen(cache, tmp_path / "downloads", release)
    if mode == "conditional":
        for name in frozen.NEURAL:
            direct = read_json(out / ("direct-" + name) / "development.json")
            assert np.isfinite(direct["R"]) and len(direct["cases"]) == 4
            assert (out / ("direct-" + name) / "head.pt").is_file()
    if research:
        assert (
            read_json(out / "paired-development.json")["research_relative_criteria_met"]
            is False
        )
    results = read_json(out / "complete.json")["results"]
    expected = list(description_cases(corpus, 2, 4))
    for name in frozen.DESC:
        with np.load(out / f"description-development-{name}.npz") as data:
            assert data["endpoints"].tolist() == [list(pair) for h, pair in expected]
            assert data["horizon_minutes"].tolist() == [
                HORIZONS[h] for h, pair in expected
            ]
            assert np.isfinite(data["truth"]).sum() == 12 * 6
        assert np.isfinite(results[name + "/U"])
        assert (
            sum(read_json(out / f"direction-development-{name}.json")["support"]) == 3
        )
    for name in frozen.ORDER:
        assert (out / f"order-{name}.npz").exists()
    for name in frozen.PCA:
        assert (
            len((out / f"history-development-{name}.jsonl").read_text().splitlines())
            == 4
        )
    package = Path(read_json(out / "export-receipt.json")["file"])
    assert assets.verify_package(package)["files"] > 30
    assert frozen.run_frozen(cache, tmp_path / "downloads", release) == out
    assert frozen.complete_evidence(out)
    if mode == "conditional":
        manifest = read_json(out / "complete.json")
        manifest["files"].pop("direct-P2-42/development.json")
        json_file(out / "complete.json", manifest)
        assert not frozen.complete_evidence(out)


def test_projection_at_extreme_scale_and_device_preflight():
    from src.run import projection_preflight
    from src.model import calibrate
    from src.views import U

    assert projection_preflight(torch.device("cpu"))["finite_backward"]
    raw = torch.zeros((1, 16, 7), dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        raw[0, -1, 4] = 32.0
    info = torch.tensor([[0.0, 0.0, np.log1p(0.1), 0.0, 1.0]], dtype=torch.float64)
    y = calibrate(raw, info, raw.new_ones(1), torch.from_numpy(U))
    assert abs(y[0, -1, 4].expm1().item() - 0.1) < 1e-12
    assert not y[0, :-1, 4].any()
    y.square().sum().backward()
    assert raw.grad.isfinite().all()


def test_real_readouts_on_synthetic_direction_and_replayable_queries(tmp_path):
    from src.metrics import evaluate_endpoint, prices
    from src.model import StateModel
    from src.panel import score_state
    from src.metrics import direction

    c = synthetic_corpus(tmp_path)
    sh = c.shard(1)
    stats = blank_stats()
    m = StateModel("P3", stats, width=168, heads=3, layers=1, ffn=48, film_width=16)
    rows = [
        {
            "source": 1,
            "row": i,
            "truth": direction(np.log(sh.bars[0]["v"][i - 64 : i + 1, 3])),
        }
        for i in (100, 170, 240)
    ]
    report = score_state(m, c, stats, rows)
    assert len(report["cases"]) == 3
    for name in ("description", "history"):
        assert sum(report[name]["support"]) == 3 and sum(report[name]["nonfinite"]) == 0
    dest = tmp_path / "queries.npz"
    evidence = evaluate_endpoint(
        m, c, stats, 1, 240, 0, np.random.default_rng(2), query_path=dest
    )
    with np.load(dest) as data:
        w = data["weight"]
        mask = (w > 0) & np.isfinite(data["truth"][:, 0])
        recovered = np.average(
            (data["deployed"][mask, 0] - data["truth"][mask, 0]) ** 2, weights=w[mask]
        )
        np.testing.assert_allclose(recovered, evidence["R_terms"]["deployed"][0])
        recalculated = prices(data["deployed"], data["anchor"])
        near = (data["period"] == 0) & (data["age"] > 0) & (data["age"] <= 16) & mask
        tail = np.quantile(abs(recalculated[near, 3] - data["physical"][near, 3]), 0.95)
        np.testing.assert_allclose(tail, evidence["strata"]["0/1_16"]["ohlc_p95"][3])


def test_future_tokens_cannot_change_any_earlier_encoder_layer():
    from src.model import Encoder

    torch.manual_seed(305)
    e = Encoder(width=168, heads=3, ffn=96, layers=6)
    x = torch.randn(1, 9, 28)
    ctx = torch.randn(1, 9, 8)
    p = torch.zeros((1, 9), dtype=torch.long)
    ends = torch.arange(-8, 1, dtype=torch.float32)
    geom = torch.stack((ends - 1, ends, ends - 1, ends, torch.ones_like(ends)), 1)[None]
    valid = torch.ones((1, 9), dtype=torch.bool)
    saved = []
    hooks = [
        layer.register_forward_hook(
            lambda m, args, o: saved.append(o[0].detach().clone())
        )
        for layer in e.layers
    ]
    with torch.no_grad():
        a = e(x, ctx, p, geom, valid)
        x[:, 5:, :] += 12
        b = e(x, ctx, p, geom, valid)
    for hook in hooks:
        hook.remove()
    for first, second in zip(saved[:6], saved[6:]):
        torch.testing.assert_close(first[:, :5], second[:, :5], rtol=0, atol=0)
    assert torch.max(abs(a - b)) > 1e-3
