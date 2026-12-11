import copy
import csv
import gzip
import hashlib
import io
import json
import tarfile

import numpy as np
import pytest
import torch

from src.common import DESIGN, ROOT, save_json, sha
from src import delivery
from src.delivery import case_table
from src.diagnose import audit_seed
from src.market import HI, LO, CONFIG, input_oracle, returns
from src.model import Learner
from src.parents import assets
from src.prices import price_inputs, quotes
from src.readout import fit, packed_control, predict
from src.scoring import STAGES, block_counts, metrics, paired_hits, seed_verdict, turns
from src.taps import extract, observe


def synthetic_rows(n=6):
    from src.prepare import BAR

    rng = np.random.default_rng(91)
    raw = np.zeros((n, 512), dtype=BAR)
    steps = rng.normal(0, 2, (n, 512))
    close = 100 * np.exp(np.cumsum(steps, axis=1) / 10000)
    op = np.concatenate((np.full((n, 1), 100.0), close[:, :-1]), axis=1)
    raw["time"] = np.arange(512)[None, :]
    raw["value"][..., 0] = op
    raw["value"][..., 1] = np.maximum(op, close) * 1.0001
    raw["value"][..., 2] = np.minimum(op, close) / 1.0001
    raw["value"][..., 3] = close
    return raw


def tiny_net():
    cfg = {
        **DESIGN,
        "width": 16,
        "heads": 2,
        "ff_width": 24,
        "layers": 2,
        "state": 8,
        "decoder_width": 16,
        "decoder_heads": 2,
        "decoder_ff": 24,
        "decoder_layers": 2,
        "address_channels": 3,
    }
    torch.manual_seed(12)
    return Learner(cfg).eval().requires_grad_(False)


def test_taps_and_regular_forward_are_identical_and_frozen():
    net = tiny_net()
    rows = synthetic_rows(2)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    x = torch.tensor(price_inputs(rows["value"][..., :4], rows["time"], [1, 1]))
    with torch.no_grad():
        z = net.encoder(x)
        expected = quotes(net.decode(z), torch.tensor([100.0, 100.0])).numpy()
        with observe(net) as taps:
            got = net.encoder(x)
            torch.testing.assert_close(got, z, rtol=0, atol=0)
            torch.testing.assert_close(
                net.encoder.final(taps["last"]), z, rtol=0, atol=0
            )
        assert (
            not net.encoder.blocks[-1]._forward_hooks
            and not net.encoder.norm._forward_hooks
        )

    class Market:
        def get(self, addr, split):
            return rows[addr[0]]

    out, _ = extract(
        net,
        Market(),
        [(0, 0), (1, 0)],
        "train",
        torch.device("cpu"),
        expected,
        np.array([100.0, 100.0]),
    )
    assert out["local"].shape == (2, 194, 16)
    assert out["last"].shape == (2, 16) and out["z"].shape == (2, 8)
    for k, v in net.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    assert not any(p.grad is not None or p.requires_grad for p in net.parameters())


def test_input_inverse_and_center_alignment():
    rows = synthetic_rows()
    q = rows["value"][..., :4]
    x = price_inputs(q, rows["time"], [1] * len(q))
    np.testing.assert_allclose(input_oracle(x), returns(q), atol=1e-5)
    assert returns(q)[:, LO : HI - 1].shape == (len(q), 193)
    assert np.arange(512)[LO + 1 : HI - 1][256 - 200] == 311


def test_ridge_training_centering_restores_and_predicts_heldout(tmp_path):
    torch.manual_seed(37)
    x = torch.randn(260, 5, dtype=torch.float64)
    y = x @ torch.randn(5, 9, dtype=torch.float64) + 3.7
    model = fit(x[:200], y[:200])
    before = copy.deepcopy(model)
    out = predict(model, x[200:])
    assert np.mean((out - y[200:].numpy()) ** 2) < 0.04
    path = tmp_path / "reader.pt"
    torch.save(model, path)
    reread = torch.load(path, weights_only=True)
    np.testing.assert_array_equal(out, predict(reread, x[200:]))
    for k, v in before.items():
        if isinstance(v, torch.Tensor):
            torch.testing.assert_close(model[k], v, rtol=0, atol=0)
    local = torch.randn(200, 4, 3)
    target = local[:, 1:, 1] - local[:, :-1, 1]
    reader = fit(local[:150], target[:150], local=True)
    assert np.mean((predict(reader, local[150:]) - target[150:].numpy()) ** 2) < 0.02


def test_packed_control_is_full_rank_without_model_weights():
    rng = np.random.default_rng(8)
    y = rng.normal(size=(4, 511))
    # Columns are the first 511 rows of an orthogonal 768-point DCT.
    basis = packed_control(np.eye(511))
    np.testing.assert_allclose(packed_control(y) @ basis.T, y, atol=2e-12)


def test_turns_use_both_sides_and_strict_deadband():
    t = np.array([[2.0, -3.0, 1.0, 1.0, 0.0, -2.0, 0.5, -0.5]])
    p = t.copy()
    c, flat = turns(t)
    np.testing.assert_array_equal(c, [[1, -1, 0, 0, 0, 0, 0]])
    assert flat[0, -1]
    good = metrics(block_counts(t, p, np.array([3])))
    assert good["macro_f1"] == 1 and good["turn_amplitude_skill"] == 1
    p[0, 1] = 0
    m = metrics(block_counts(t, p, np.array([3])))
    assert m["hit_peak"] == 0 and m["hit_valley"] == 0
    both = paired_hits(t, t, p)
    assert both["peak"]["upstream_only"] == 1 and both["valley"]["upstream_only"] == 1


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([True, False, False, False], "local_to_last"),
        ([True, True, False, False], "last_to_z"),
        ([True, True, True, False], "z_to_decoder"),
        ([True, False, True, False], "nonmonotone"),
        ([False, False, False, False], "no_reliable_local_read"),
    ],
)
def test_attribution_requires_ordered_readability(flags, expected):
    stages = {k: {"readable": v} for k, v in zip(STAGES, flags)}
    trans = {
        a + "_to_" + b: {"supported_drop": True} for a, b in zip(STAGES, STAGES[1:])
    }
    assert seed_verdict(stages, trans, True) == expected
    assert seed_verdict(stages, trans, False) == "control_inconclusive"
    for v in trans.values():
        v["supported_drop"] = False
    if expected.endswith(("last", "z", "decoder")):
        assert seed_verdict(stages, trans, True) == "boundary_inconclusive"


def test_asset_archive_only_extracts_two_expected_members(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    work = tmp_path / "work"
    parent.mkdir()
    work.mkdir()
    data = {
        "checkpoint.pt": b"weight-fixture",
        "development/prices-1.npz": b"array-fixture",
        "../outside": b"untrusted",
    }
    arc = parent / "seed-42.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        for name, blob in data.items():
            item = tarfile.TarInfo(name)
            item.size = len(blob)
            tf.addfile(item, io.BytesIO(blob))
    spec = {
        "archive": arc.name,
        "archive_sha256": sha(arc),
        "checkpoint_sha256": hashlib.sha256(data["checkpoint.pt"]).hexdigest(),
        "price_sha256": hashlib.sha256(data["development/prices-1.npz"]).hexdigest(),
    }
    monkeypatch.setitem(CONFIG["parents"], "42", spec)
    with assets(parent, work, 42) as (ck, prices):
        assert ck.read_bytes() == data["checkpoint.pt"]
        assert prices.read_bytes() == data["development/prices-1.npz"]
    assert not (tmp_path / "outside").exists()
    assert not list(work.iterdir())


def test_completed_readouts_are_identity_and_digest_checked(tmp_path):
    for name in ("paired.npz", "scores.json", "readouts.pt"):
        (tmp_path / name).write_bytes(b"fixture")
    identity = {"release": "x"}
    save_json(
        tmp_path / "complete.json",
        {
            "identity": identity,
            "seed": 42,
            "members": {
                k: sha(tmp_path / k)
                for k in ("paired.npz", "scores.json", "readouts.pt")
            },
        },
    )
    audit_seed(tmp_path, identity, 42)
    with pytest.raises(ValueError):
        audit_seed(tmp_path, identity, 43)
    (tmp_path / "paired.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        audit_seed(tmp_path, identity, 42)


def test_case_table_deterministic_and_positions_correct(tmp_path):
    a = np.ones((1, 193))
    a[0, 57] = -2
    for seed in (42, 43):
        p = tmp_path / f"seed-{seed}"
        p.mkdir()
        np.savez(
            p / "paired.npz",
            **{k: a for k in ("truth", *STAGES)},
            panel_row=[0],
            contract=["fixture"],
            time=np.arange(192)[None, :],
            lag=np.arange(256, 64, -1),
            block=[10],
        )
    table = tmp_path / "centers.csv.gz"
    case_table(tmp_path, table)
    first = table.read_bytes()
    with gzip.open(table, "rt") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 384
    assert rows[56]["position_1based"] == "312" and rows[56]["truth_class"] == "1"
    case_table(tmp_path, table)
    assert table.read_bytes() == first


def test_copied_parent_core_is_exact():
    origins = json.loads((ROOT / "configs/provenance.json").read_text())[
        "copied_verbatim"
    ]
    for path, digest in origins.items():
        assert sha(ROOT / path) == digest


def test_review_archive_contains_restorable_readouts_and_is_repeatable(
    tmp_path, monkeypatch
):
    code = tmp_path / "source"
    work = tmp_path / "output"
    code.mkdir()
    work.mkdir()
    (code / "README.md").write_text("fixture")
    save_json(code / "release.json", {"files": {"README.md": sha(code / "README.md")}})
    monkeypatch.setattr(delivery, "ROOT", code)
    identity = {"release": "synthetic"}
    save_json(work / "identity.json", identity)
    transitions = {
        a + "_to_" + b: {"supported_drop": a == "z"} for a, b in zip(STAGES, STAGES[1:])
    }
    for seed in (42, 43):
        p = work / f"seed-{seed}"
        p.mkdir()
        a = np.ones((1, 193))
        a[0, 57] = -2
        arrays = {
            k: a for k in ("truth", "donor_truth", "packed", "wrong_packed", *STAGES)
        }
        arrays.update(
            panel_row=[0],
            addresses=[[1, 0]],
            donors=[[2, 0]],
            block=[8],
            contract=["contract"],
            product=["fixture"],
            time=np.arange(192)[None, :],
            lag=np.arange(256, 64, -1),
        )
        np.savez(p / "paired.npz", **arrays)
        save_json(
            p / "scores.json",
            {
                "verdict": "z_to_decoder",
                "controls_ok": True,
                "transitions": transitions,
            },
        )
        save_json(p / "complete.json", {})
        save_json(p / "replay.json", {})
        torch.save({"coefficient": torch.ones(1)}, p / "readouts.pt")
    path, result = delivery.export(work, identity)
    original = path.read_bytes()
    assert result == "z_to_decoder"
    with tarfile.open(path) as tf:
        assert (
            tf.extractfile("seed-42/readouts.pt").read()
            == (work / "seed-42/readouts.pt").read_bytes()
        )
    delivery.export(work, identity)
    assert path.read_bytes() == original
