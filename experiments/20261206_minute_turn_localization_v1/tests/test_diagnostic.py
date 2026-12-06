import json
import hashlib

import numpy as np
import pytest
import torch

from src.common import ROOT
from src.dataset import make_shard, Corpus, snapshot, preparation_recipe
from src.views import blank_stats, sample
from src.frozen import (
    CFG,
    PANELS,
    Embedding,
    BlockExperts,
    StateModel,
    extract,
    price_from_p3,
)
from src.data import make_input, minute_rows, tensor_batch
from src.probe import Reader, fit_reader, outputs, predict, shifted_indices
from src.run import product_swap
from src.scoring import timing, verdict

torch.set_num_threads(1)
cpu = torch.device("cpu")


def test_sources_cache_and_partition():
    source = json.loads((ROOT / "configs/source.json").read_text())
    for target, item in source.items():
        assert (
            hashlib.sha256((ROOT / target).read_bytes()).hexdigest() == item["sha256"]
        )
    assert len(preparation_recipe()) == 64
    fit = json.loads((ROOT / "configs/fit.json").read_text())["rows"]
    files = snapshot()["files"]

    def contracts(rows):
        return {files[s]["contract"] for s, _, _ in rows}

    assert len(fit) == len(set(tuple(r[:2]) for r in fit)) == CFG["fit_limit"]
    assert contracts(fit).isdisjoint(contracts(PANELS["decision"]))
    assert {w for _, _, w in fit}.isdisjoint(w for _, _, w in PANELS["decision"])
    ix = product_swap(PANELS["decision"], files)
    np.testing.assert_array_equal(np.sort(ix), np.arange(512))
    assert (ix != np.arange(512)).all()


@pytest.mark.parametrize("old", [True, False])
def test_extracts_original_state_and_minute_rows(tmp_path, old):
    clock = int(np.datetime64("2022-07-04T21:00", "m").astype(int)) + np.arange(330)
    x = np.arange(330)
    close = 100 + 0.01 * x + 0.05 * np.sin(0.61 * x)
    bars = np.column_stack(
        (close, close + 0.02, close - 0.03, close, x % 17, x + 400, x + 403)
    )
    days = np.unique(clock // 1440)
    groups, _ = make_shard(
        tmp_path / "s0000",
        dict(id=0, product="ag", contract="SHFE.ag202312", symbol="SHFE.ag2312"),
        clock,
        bars,
        clock,
        days,
        np.ones_like(days),
    )
    (tmp_path / "catalogue.json").write_text(json.dumps(dict(groups=groups)))
    c = Corpus(tmp_path)
    sh = c.shard(0)
    end = 290
    rows = [[0, end, int((sh.trade_day[end] + 3) // 7)]]
    stats = blank_stats()
    if old:
        model = StateModel("P3", stats, layers=1, ffn=128)
        model.history.detail = BlockExperts(768, "fixed", CFG["detail_scale"])
    else:
        model = Embedding("moe", stats, 42)
    model.eval().requires_grad_(False)
    got = extract(model, c, stats, rows, {"0": 0.01}, int(sh.flags[end, 0]), cpu)
    s = sample(sh, end, stats)
    ix = minute_rows(s)
    with torch.no_grad():
        if old:
            z = model.encode([s])
            post, _, _ = model.read_ragged(
                z, [(s.query, s.period, s.current, s.block, s.slot, ix)]
            )[0]
            ref = price_from_p3(post, s.anchor)[None]
        else:
            b = tensor_batch([make_input(s, sh, end)], cpu)
            z, _ = model.encode(b)
            ref = model.prices(z, b["query"], got["anchor"])
    torch.testing.assert_close(got["z"], z, rtol=0, atol=0)
    torch.testing.assert_close(got["base"], ref, rtol=0, atol=0)
    assert got["h"].shape == (1, 64, 768) and not got["h"].requires_grad
    torch.testing.assert_close(got["truth"][0], torch.tensor(s.physical[ix, :4]))


def test_positive_controls_and_frozen_prices():
    torch.manual_seed(82)
    n = 48
    bank = dict(
        z=torch.randn(n, 768),
        h=torch.randn(n, 64, 768),
        wall=torch.arange(64)[None].repeat(n, 1),
        anchor=torch.full((n,), 100.0, dtype=torch.float64),
        tick=torch.ones(n, dtype=torch.float64),
        query=torch.zeros(n, 64, 10),
        base=torch.full((n, 64, 4), 100.0, dtype=torch.float64),
    )
    bank["wall"][:, 24:] += 50
    index = shifted_indices(bank["wall"].numpy())
    assert (index[:, :24] < 24).all() and (index[:, 24:] >= 24).all()
    initial = Reader(bank)
    ix = torch.arange(n)
    torch.testing.assert_close(
        outputs(initial, bank, ix, "state"), bank["base"], rtol=0, atol=0
    )
    # Matched reader can learn a coarse signal from z, and a position-specific signal from H.
    for mode in ("state", "tokens"):
        delta = (
            bank["z"][:, 0, None].expand(-1, 64)
            if mode == "state"
            else bank["h"][:, :, 0]
        )
        bank["truth"] = 100 + delta[:, :, None].double().repeat(1, 1, 4)
        model, _ = fit_reader(bank, mode, cpu, steps=60, batch=16)
        p = predict(model, bank, mode)
        assert (
            np.abs(p - bank["truth"].numpy()).mean()
            < np.abs(delta.numpy()).mean() * 0.92
        )
        assert np.all(p[:, :, 1] >= np.maximum(p[:, :, 0], p[:, :, 3]))
        assert np.all(p[:, :, 2] <= np.minimum(p[:, :, 0], p[:, :, 3]))


def test_null_and_two_seed_stop():
    c = np.tile([100.0, 103.0, 101.0, 103.0], 16)[None, :, None]
    p = np.tile(c, (2, 1, 4))
    null = timing(p, p, np.tile(np.arange(64), (2, 1)))
    assert 0 < null["random_location_expected"] < null["observed"]
    keys = (
        "state_vs_original",
        "state_vs_wrong_window",
        "tokens_vs_original",
        "tokens_vs_state",
        "tokens_vs_misaligned",
    )
    fake = {
        f"{a}-{s}": {"comparisons": {k: {"pass_all": s == 42} for k in keys}}
        for a in ("P3", "MoE")
        for s in (42, 43)
    }
    assert verdict(fake)["P3"]["decision"] == "inconclusive_stop"
    for v in fake.values():
        for score in v["comparisons"].values():
            score["pass_all"] = True
    assert verdict(fake)["MoE"]["decision"] == "both_readout_and_aggregation"


def test_stage_export_restore_resume_on_synthetic_data(tmp_path, monkeypatch):
    from src import run, assets

    # Small isolated source seal for the real package/restore functions.
    fake_root = tmp_path / "sealed"
    fake_root.mkdir()
    (fake_root / "release.json").write_text(
        json.dumps({"files": {}, "reports_at_release": {}})
    )
    monkeypatch.setattr(assets, "ROOT", fake_root)
    members = [[0, 100 + i * 100, 1 + i % 2] for i in range(12)]
    sh = torch.Generator().manual_seed(17)
    anchor = torch.full((12,), 100.0, dtype=torch.float64)
    series = torch.randint(0, 5, (12, 64), generator=sh).double() + 100
    series[:, 2] = series[:, 1]
    truth = torch.stack([series, series + 1, series - 1, series], -1)
    bank = dict(
        z=torch.randn(12, 768, generator=sh),
        h=torch.randn(12, 64, 768, generator=sh),
        anchor=anchor,
        tick=torch.ones(12, dtype=torch.float64),
        truth=truth,
        wall=torch.arange(64).repeat(12, 1),
        query=torch.zeros(12, 64, 10),
        base=truth.clone() + 0.05 * torch.randn(12, 64, 1, generator=sh).double(),
    )
    saved = dict(
        week=np.array([r[2] for r in members]),
        source=np.zeros(12, dtype=int),
        row=np.arange(12),
    )
    monkeypatch.setattr(run, "verified_source", lambda *a: (None, saved))
    monkeypatch.setattr(run, "extract", lambda *a: bank.copy())
    monkeypatch.setattr(run, "check_replay", lambda *a: None)
    monkeypatch.setattr(
        run, "PANELS", dict(decision=members, tick_by_source={"0": 1.0})
    )
    monkeypatch.setattr(run, "snapshot", lambda: dict(files=[dict(product="toy")]))
    monkeypatch.setitem(CFG, "steps", 2)
    monkeypatch.setitem(CFG, "batch", 8)
    folder = tmp_path / "work" / "P3-42"
    download = tmp_path / "download"
    download.mkdir()
    args = ("P3-42", folder, download, None, None, None, cpu, dict(commit="test"))
    result, receipt = run.run_source(*args)
    assert receipt["restored_prices_exact"] and "misaligned" in result["scores"]
    assert run.run_source(*args) == (result, receipt)
