import csv
import json
import re
import sys
import tarfile
from pathlib import Path
import numpy as np
import pytest
import torch

from src.align import (
    FIELDS,
    NO_CENTER,
    path_diagnostics,
    price_fields,
    price_turns,
    read_fields,
)
from src.assets import BAR, PROTOCOL, digest_ints, parent_identity, read_panel
from src.common import DESIGN, sha
from src.compare import compare_panel, draw, encode, grid_turns, verify_draw
from src.gallery import write_gallery
from src.model import Learner, scalar_key
from src.reader import QuoteReader
from src.report import example_table, summarize
from src import run as runner

torch.set_num_threads(2)


def test_binds_each_supported_parent_without_mixing_data_or_budgets(tmp_path):
    download = tmp_path / "download"
    download.mkdir()
    source = download / "development-decision.json"
    releases = [
        PROTOCOL["parent_release_sha256"],
        *PROTOCOL["compatible_parent_releases"],
    ]
    assert len(set(releases)) == len(releases)
    for release in releases:
        identity = {"release": release, "catalog": PROTOCOL["catalog_sha256"]}
        verdict = {"identity": identity, "seeds": [42, 43], "steps": 4096}
        source.write_text(json.dumps(verdict))
        assert parent_identity(tmp_path) == identity
        for bad in (
            {"steps": 8192},
            {"identity": {**identity, "release": "unapproved"}},
            {"identity": {**identity, "catalog": "other data"}},
        ):
            source.write_text(json.dumps({**verdict, **bad}))
            with pytest.raises(ValueError, match="Unexpected parent"):
                parent_identity(tmp_path)


def fake_menu():
    sequence = np.array(
        [[-24, 0, 0, 8, 5, -4], [8, 0, 16, -16, 30, 7], [24, 8, 10, 0, 1, 0]], float
    )
    values = np.resize(sequence, (1, 512, 6))
    keys = values.copy()
    keys[:, :, :4] = np.arcsinh(0.1 * values[:, :, :4])
    keys[:, :, 4] = np.log1p(values[:, :, 4]) / 10
    keys[:, :, 5] = np.arcsinh(values[:, :, 5]) / 8
    valid = np.ones_like(keys, bool)
    valid[:, 0, 3] = False
    valid[:, :, 4] = False
    b = {
        k: torch.from_numpy(v)
        for k, v in {
            "keys": keys.astype("f4"),
            "ids": values.astype("i8"),
            "valid": valid,
        }.items()
    }

    class MatchedQueries:
        width = 64

        def queries(self, z, length):
            q = scalar_key(b["keys"], self.width)
            return q if z[0, 0] == 0 else q.roll(1, 1)

    return values, b, MatchedQueries()


def test_same_window_menu_wrong_state_fixed_grid_and_no_activity_readout():
    v, b, model = fake_menu()
    true = np.where(b["valid"].numpy(), v, np.nan)
    blind = true[:, :, :4].copy()
    blind[:, :, 1] = 0
    z = torch.zeros(1, 768)
    result = read_fields(model, z, 1 + z, b, true, blind, PROTOCOL["grid_bp_segments"])
    assert np.nanmin(result["hit"][:, :, 0]) == 1
    assert np.nanmax(result["wrong_state_hit"][:, 1:, 0]) == 0
    assert np.isnan(result["hit"][0, :, 4]).all() and np.isnan(result["hit"][0, 0, 3])
    assert result["reader_menu_hit"].shape[-1] == 4
    assert result["reader_menu_hit"][0, 2, 1] == 0 and result["hit"][0, 2, 1] == 1
    assert 0.66 < result["chance"][0, 0, 1] < 0.68
    assert result["mode_hit"][0, 0, 1] == 1 and result["mode_hit"][0, 2, 1] == 0
    np.testing.assert_allclose(
        result["grid_bp"][:, :, :4], true[:, :, :4], atol=0.05, equal_nan=True
    )
    np.testing.assert_allclose(
        result["grid_oracle_error_bp"],
        np.where(np.isfinite(blind), 0, np.nan),
        equal_nan=True,
    )
    assert np.isnan(result["retrieval_turn_probability"][0, [0, -1]]).all()
    np.testing.assert_allclose(
        result["retrieval_turn_probability"][0, 1:-1].sum(-1), 1, atol=1e-6
    )


def test_tied_scores_do_not_award_credit_for_picking_a_convenient_column():
    v, b, base = fake_menu()

    class NoSignal:
        width = base.width

        def queries(self, z, length):
            return torch.zeros(1, length, 6, base.width)

    z = torch.zeros(1, 768)
    out = read_fields(NoSignal(), z, z, b, v, v[:, :, :4], PROTOCOL["grid_bp_segments"])
    np.testing.assert_array_equal(out["hit"], out["chance"])
    assert out["top_count"][0, 0, 0] == 512
    assert abs(out["retrieved_top_mean"][0, 0, 0] - v[0, :, 0].mean()) < 1e-5
    assert out["grid_bp"][0, 0, 0] == 0 and out["grid_top_count"][0, 0, 0] > 1


def test_prior_drift_decomposes_and_turns_are_at_the_correct_center():
    c = np.full(512, 100.0)
    c[309:314] = [100, 101, 105, 102, 102]
    true = np.repeat(c[:, None], 4, axis=1)[None]
    pred = true.copy()
    pred[:, 100:] *= 1.01
    d = path_diagnostics(true, pred)
    assert (
        d["close_error_log_bp"][0, 311] > 99
        and abs(d["local_close_error_log_bp"][0, 311]) < 1e-9
    )
    np.testing.assert_allclose(d["diagnostic_reanchored_ohlc"][0, 311], true[0, 311])
    np.testing.assert_allclose(
        d["close_error_log_bp"], d["prior_drift_log_bp"] + d["local_close_error_log_bp"]
    )
    np.testing.assert_array_equal(
        grid_turns(price_fields(true)[:, :, 3]), price_turns(true)
    )
    assert price_turns(true)[0, 311] == 1 and 511 - 311 == 200
    assert (price_turns(true)[0, [0, -1]] == NO_CENTER).all()
    with pytest.raises(AssertionError):
        verify_draw(pred, true)


def bars(start, offset):
    v = np.empty(512, dtype=BAR)
    v["time"] = np.arange(start, start + 512)
    op = 1000 + np.arange(512) % 11 + offset
    cl = op + np.arange(512) % 3 - 1
    v["value"] = np.stack(
        [
            op,
            np.maximum(op, cl) + 1,
            np.minimum(op, cl) - 1,
            cl,
            np.arange(512) % 9,
            op,
            op + 1,
        ],
        -1,
    )
    return v


def test_synthetic_archive_replays_and_exports_aligned_rows(tmp_path, monkeypatch):
    torch.manual_seed(12)
    dev = torch.device("cpu")
    model = Learner(
        {**DESIGN, "width": 32, "layers": 1, "ff_width": 64, "heads": 4}
    ).eval()
    reader = QuoteReader().eval()
    torch.nn.init.normal_(reader.out[-1].weight, std=0.01)
    raw = np.stack([bars(10000, 0), bars(12000, 5)])

    class SyntheticCache:
        def window(self, addr, period):
            return raw[int(addr[0])], "synthetic", "DEMO"

    addresses = np.array([[0, 0], [1, 0]])
    matches = addresses[::-1].copy()
    blocks = np.array([0, 0])
    inside = np.ones(2, bool)
    spec = {
        "windows": 2,
        "addresses_sha256": digest_ints(addresses),
        "matches_sha256": digest_ints(matches),
        "blocks_sha256": digest_ints(blocks),
        "whole_block_sha256": digest_ints(inside),
    }
    monkeypatch.setitem(PROTOCOL["panels"], "1", spec)
    true = raw["value"][:, :, :4].copy()
    with torch.no_grad():
        z = encode(model, raw, 1, dev)
        own = draw(reader, z, true[:, 0, 0], 16)
        wrong = draw(reader, z.flip(0), true[:, 0, 0], 8)
    file = tmp_path / "prices-1.npz"
    stored = dict(
        true=true,
        state=own,
        shuffle=wrong,
        addresses=addresses,
        match=matches,
        time=raw["time"],
        product=np.array(["synthetic", "synthetic"]),
        market_block=blocks,
        whole_block=inside,
        matched=inside,
        turn_deadband_log_bp=0.5,
    )
    np.savez(file, **stored)
    complete = {"outputs": {file.name: sha(file)}}
    p, v, donors = read_panel(tmp_path, SyntheticCache(), 1, complete)
    result, proof = compare_panel(model, reader, p, v, donors, 1, dev)
    assert max(proof.values()) == 0
    snap = summarize(result)
    rs = snap["age_bands"]["0-511"]["fields"]["upper_wick"]["all"]
    four = (
        "hit_and_reader_within_1bp",
        "hit_and_reader_outside_1bp",
        "miss_and_reader_within_1bp",
        "miss_and_reader_outside_1bp",
    )
    assert sum(rs[k] for k in four) == pytest.approx(1024)
    path = tmp_path / "example.csv"
    example_table(path, result, 0, 42, 1)
    with path.open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 512 * len(FIELDS)
    row = table[311 * 6 + 1]
    assert (
        row["bar_1based"] == "312"
        and row["lag"] == "200"
        and row["field"] == "upper_wick"
    )
    assert float(row["true_high"]) == true[0, 311, 1]
    assert table[4]["reader_fields_bp"] == "" and table[3]["observed_fields"] == ""
    html = tmp_path / "example.html"
    write_gallery(html, result, 0, 42, 1)
    content = html.read_text()
    payload = json.loads(
        re.search(
            r'<script id="window-data" type="application/json">(.*?)</script>', content
        ).group(1)
    )
    assert payload["true"][311] == true[0, 311].tolist()
    assert (
        payload["observed_fields"][0][3] is None and len(payload["grid_bp"][311]) == 4
    )
    shifted = stored["time"].copy()
    shifted[0, 311] += 1
    np.savez(file, **{**stored, "time": shifted})
    with pytest.raises(ValueError, match="time"):
        read_panel(tmp_path, SyntheticCache(), 1, {"outputs": {file.name: sha(file)}})


def test_publish_verified_review_or_reject_an_altered_file(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    for seed in (42, 43):
        development = parent / f"seed-{seed}" / "development"
        development.mkdir(parents=True)
        (development / "complete.json").write_text(f'{{"synthetic_seed":{seed}}}')
    out = tmp_path / "analysis"
    out.mkdir()
    monkeypatch.setattr(runner, "release", lambda: "synthetic_audit")
    monkeypatch.setattr(
        runner, "parent_identity", lambda p: {"release": "synthetic_parent"}
    )
    monkeypatch.setattr(runner, "cuda_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda dev: "synthetic")
    monkeypatch.setattr(runner, "Cache", lambda folder: None)
    monkeypatch.setitem(
        runner.PROTOCOL, "panels", {"1": {"windows": 1, "example_index": 0}}
    )
    complete = {
        "checkpoint": "ck",
        "readers": "reader",
        "outputs": {"prices-1.npz": "panel"},
    }
    monkeypatch.setattr(runner, "load_models", lambda *args: (None, None, complete))
    monkeypatch.setattr(runner, "read_panel", lambda *args: (None, None, None))
    monkeypatch.setattr(
        runner,
        "compare_panel",
        lambda *args: ({"sentinel": np.arange(2)}, {"own_max_error_bp": 0}),
    )
    monkeypatch.setattr(
        runner, "summarize", lambda data: {"count": len(data["sentinel"])}
    )
    monkeypatch.setattr(
        runner, "example_table", lambda file, *args: file.write_text("csv")
    )
    monkeypatch.setattr(
        runner, "write_gallery", lambda file, *args: file.write_text("html")
    )
    runner.run(parent, out)
    with tarfile.open(out / "field-readback-review.tar.gz") as archive:
        assert set(archive.getnames()) == {
            "summary.json",
            *[
                f"example-seed-{s}-1m.{ext}"
                for s in (42, 43)
                for ext in ("csv", "html")
            ],
        }
    with np.load(out / "details/seed-42-1m.npz") as detail:
        assert detail["sentinel"].tolist() == [0, 1]
    monkeypatch.setattr(
        runner,
        "cuda_device",
        lambda: pytest.fail("Completed output must be verified without rerunning"),
    )
    runner.run(parent, out)
    receipt_file = out / "receipt.json"
    receipt = json.loads(receipt_file.read_text())
    predecessor = json.loads((runner.ROOT / "experiment.json").read_text())[
        "predecessor"
    ]
    receipt["identity"]["release"] = predecessor["release_sha256"]
    receipt_file.write_text(json.dumps(receipt))
    runner.run(parent, out)
    archive_name = "field-readback-review.tar.gz"
    archive_sha = receipt["files"].pop(archive_name)
    receipt_file.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="changed"):
        runner.run(parent, out)
    receipt["files"][archive_name] = archive_sha
    receipt_file.write_text(json.dumps(receipt))
    (out / "example-seed-43-1m.csv").write_text("edited")
    with pytest.raises(ValueError, match="changed"):
        runner.run(parent, out)


def test_cli_reads_complete_parents_and_writes_to_the_expanded_disk(
    tmp_path, monkeypatch
):
    assert runner.OUTPUT_DIR == Path("/root/autodl-tmp/babel-field-readback")
    assert runner.TRAINING_DIR == Path("/root/autodl-tmp/babel-single-period-v3")
    new = tmp_path / "expanded/babel-single-period-v3"
    previous = tmp_path / "expanded/babel-single-period-v2"
    old = tmp_path / "system/babel-single-period-v2"
    custom = tmp_path / "custom"
    monkeypatch.setattr(runner, "TRAINING_DIR", new)
    monkeypatch.setattr(runner, "PREVIOUS_TRAINING_DIR", previous)
    monkeypatch.setattr(runner, "LEGACY_TRAINING_DIR", old)
    monkeypatch.delenv("BABEL_WORK", raising=False)
    monkeypatch.setattr(sys, "argv", ["src.run"])
    calls = []
    monkeypatch.setattr(
        runner, "run", lambda parent, output: calls.append((parent, output))
    )

    def file(root, name):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def complete(root):
        for name in (
            "download/development-decision.json",
            "cache/catalog.json",
            "cache/bars.bin",
        ):
            file(root, name)
        for seed in (42, 43):
            folder = root / f"seed-{seed}"
            for name in (
                "latest.json",
                "step-4096.pt",
                "readers.pt",
                "development/complete.json",
            ):
                file(folder, name)
            for period in (1, 5, 15):
                file(folder, f"development/prices-{period}.npz")

    with pytest.raises(FileNotFoundError, match="development-decision"):
        runner.main()
    complete(old)
    file(new, "download/development-decision.json")
    runner.main()
    assert calls.pop() == (old, runner.OUTPUT_DIR)
    complete(previous)
    runner.main()
    assert calls.pop() == (previous, runner.OUTPUT_DIR)
    complete(custom)
    monkeypatch.setenv("BABEL_WORK", str(custom))
    runner.main()
    assert calls.pop() == (custom, runner.OUTPUT_DIR)
    complete(new)
    runner.main()
    assert calls.pop() == (new, runner.OUTPUT_DIR)
    monkeypatch.setattr(
        sys,
        "argv",
        ["src.run", "--parent", str(old), "--output", str(tmp_path / "another")],
    )
    runner.main()
    assert calls.pop() == (old, tmp_path / "another")
    (old / "seed-43/readers.pt").unlink()
    with pytest.raises(FileNotFoundError, match="seed-43/readers.pt"):
        runner.main()
    assert calls == []
