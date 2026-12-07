import numpy as np
import pytest
import torch

from src.common import DESIGN
from src.data import Market
from src.evaluate import (
    calibrate,
    evaluate,
    matched_windows,
    paired_coordinates,
    shared_scope,
)
from src.model import Learner
from src.runtime import read_checkpoint, write_checkpoint
from test_contract import bars, tiny


def market_fixture():
    m = Market.__new__(Market)
    rows = []
    m.runs = []
    offset = 0
    for i, split in enumerate(("train", "calibration", "development")):
        part = bars(4096)
        part["time"] = (
            int(np.datetime64("2020-01-01", "m").astype(int))
            + i * 40320
            + np.arange(len(part))
        )
        m.runs.append(["AA", "DCE.AA203001", 1, split, offset, len(part)])
        rows.append(part)
        offset += len(part)
    m.bars = np.concatenate(rows)
    from collections import defaultdict

    m.pools = defaultdict(list)
    for i, r in enumerate(m.runs):
        m.pools[r[3], 1].append(i)
    return m


def test_frozen_pipeline_uses_one_state_and_preserves_encoder(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setitem(DESIGN, "readout_steps", 2)
    monkeypatch.setitem(DESIGN, "panel_per_period", 4)
    m = market_fixture()
    net = Learner(tiny()).encoder.eval().requires_grad_(False)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    readers = calibrate(m, net, torch.device("cpu"), 42)
    result = evaluate(m, net, readers, torch.device("cpu"), tmp_path, "development")
    assert result["60"]["status"] == "no_panel" and result["1"]["windows"] == 4
    with np.load(tmp_path / "prices-1.npz", allow_pickle=False) as z:
        assert z["true"].shape == z["state"].shape == (4, 512, 4)
        assert (
            z["turn_deadband_log_bp"] == 0.5 and "strict_false_flat" in z["score_names"]
        )
        np.testing.assert_allclose(z["state"][:, 0, 0], z["true"][:, 0, 0])
        assert z["matched"].all()
    assert (tmp_path / "gallery-1.svg").read_text().startswith("<svg")
    assert shared_scope([result, result]) == {}
    all_models = result["1"]["bands"]["1-16"]["overall"]
    for values in all_models.values():
        assert (
            values["strict_quote_order"]["flat"] + values["strict_quote_order"]["trend"]
            == values["strict_quote_order"]["other"]
        )
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())


def test_checkpoint_roundtrip_and_wrong_identity(tmp_path):
    torch.manual_seed(42)
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(2, 3)).sum().backward()
    opt.step()
    ident = {"release": "synthetic"}
    write_checkpoint(tmp_path, model, opt, ident, 42, 1, 2)
    restored = read_checkpoint(tmp_path, ident, 42)
    assert restored["step"] == 1 and restored["micro"] == 2
    torch.testing.assert_close(restored["model"]["weight"], model.weight)
    with pytest.raises(ValueError):
        read_checkpoint(tmp_path, ident, 43)
    write_checkpoint(tmp_path, model, opt, ident, 42, 2, 2)
    assert not (tmp_path / "step-1.pt").exists()
    with (tmp_path / "step-2.pt").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="digest"):
        read_checkpoint(tmp_path, ident, 42)


def test_disjoint_panel_and_donor_boundaries():
    m = market_fixture()
    panel = m.panel("development", 1, 8)
    donors = matched_windows(m, panel)
    blocks, inside = paired_coordinates(m, panel, donors)
    for i, (addr, other) in enumerate(zip(panel, donors)):
        a, b = m.get(addr, 512), m.get(other, 512)
        assert a["time"][-1] < b["time"][0] or b["time"][-1] < a["time"][0]
        if inside[i]:
            assert len(set(np.r_[a["time"], b["time"]] // 40320)) == 1


def test_packaged_inference_binds_reader_to_its_encoder(tmp_path, monkeypatch):
    from src import inference
    from src.common import sha
    from src.model import Encoder
    from src.readout import QuoteReader, save_reader_states

    monkeypatch.setattr(inference, "Encoder", lambda: Encoder(tiny()))
    ck, rd = tmp_path / "checkpoint.pt", tmp_path / "readers.pt"
    torch.save({"model": Learner(tiny()).state_dict()}, ck)
    reader = QuoteReader().eval()
    save_reader_states(rd, {"state": reader}, sha(ck))
    encoder, loaded = inference.load(ck, rd, torch.device("cpu"))
    state = inference.encode(encoder, bars(512), 1)
    torch.testing.assert_close(
        inference.reconstruct(loaded, state), inference.reconstruct(reader, state)
    )
    torch.save({"model": Learner(tiny()).state_dict()}, ck)
    with pytest.raises(ValueError, match="checkpoint"):
        inference.load(ck, rd, torch.device("cpu"))
