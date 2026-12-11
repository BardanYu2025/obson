from collections import defaultdict

import numpy as np
import torch

from src import evaluate as ev
from src.common import save_json
from src.data import Market
from src.package import witness
from src.prices import batch
from test_autoencoder import fixture, tiny


def test_blind_end_to_end_panel_restore_and_confirmation(tmp_path, monkeypatch):
    m = Market.__new__(Market)
    raw = fixture().bars.copy()
    m.bars = np.concatenate([raw] * 9)
    m.runs = []
    m.pools = defaultdict(list)
    for i in range(9):
        first = i * len(raw)
        m.bars["time"][first : first + len(raw)] = (400 + i) * 40320 + np.arange(
            len(raw)
        )
        split = "train" if i == 8 else "development"
        m.runs.append(["A", f"example{i}", 1, split, first, len(raw)])
        m.pools[split, 1].append(i)
    m.receipt = "synthetic market"
    addresses = [(i, 0) for i in range(8)]
    donors = ev.matched_windows(m, addresses)
    assert all(row is not None for row in donors)
    blocks, inside = ev.paired_coordinates(m, addresses, donors)
    assert inside.all() and len(set(blocks)) == 8
    panel = {
        "1": {
            "addresses": addresses,
            "donors": donors,
            "blocks": blocks.tolist(),
            "inside": inside.tolist(),
        }
    }
    save_json(
        tmp_path / "configs/panels.json",
        {"catalog": m.receipt, "development": panel, "final": panel},
    )
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    torch.manual_seed(4)
    net = tiny().eval()
    device = torch.device("cpu")
    observed = {k: v.clone() for k, v in net.state_dict().items()}
    target = tmp_path / "seed-42/development"
    results = ev.evaluate(m, net, device, target, "development")
    assert results["60"]["status"] == "no_panel"
    cell = results["1"]["bands"]["17-64"]
    assert cell["matched_windows"] == 8 and "dct" in cell["comparisons"]
    assert results["1"]["whole_window_paired"]["state"]["n"] == 8 * 512
    with np.load(target / "prices-1.npz", allow_pickle=False) as report:
        assert report["prediction"].shape == (8, 512, 4)
        assert report["embedding"].shape == (8, 32)
        x = batch(m, addresses[:1], False, device)["x"]
        _, y = witness(net, x, torch.tensor([m.get(addresses[0], 512)["value"][0, 0]]))
        np.testing.assert_allclose(y[0], report["prediction"][0], rtol=1e-6)
        np.testing.assert_array_equal(
            report["true"][:, 0, 0], report["prediction"][:, 0, 0]
        )
    assert (target / "gallery-1.svg").is_file()
    partial = ev.evaluate(
        m, net, device, tmp_path / "final", "final", {"1": {"17-64": ["turn"]}}
    )
    assert set(partial["1"]["bands"]) == {"17-64"}
    cell = partial["1"]["bands"]["17-64"]
    assert (
        "turn" in cell and "price" not in cell and "open_mae_bp" not in cell["metrics"]
    )
    assert not list((tmp_path / "final").glob("*.npz"))
    assert all(torch.equal(v, observed[k]) for k, v in net.state_dict().items())


def test_both_seeds_must_pass_same_capability():
    def response(price, turn):
        return {
            "1": {
                "bands": {
                    "65-256": {
                        "status": "scored",
                        "price": price,
                        "turn": turn,
                        "wicks": False,
                    }
                }
            }
        }

    assert ev.shared_scope([response(True, True), response(False, True)]) == {
        "1": {"65-256": ["turn"]}
    }
    assert ev.shared_scope([response(True, False), response(False, True)]) == {}
