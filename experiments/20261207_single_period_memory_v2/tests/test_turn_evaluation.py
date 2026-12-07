import numpy as np
import pytest
import torch

from src.common import EVALUATION
from src.readout import load_reader_states, save_reader_states
from src.score import decision, directions, metrics, score


def price_panel(close):
    return np.repeat(np.asarray(close)[:, None], 4, axis=1)


def test_inclusive_positive_and_negative_log_return_boundaries():
    bp = EVALUATION["turn_deadband_log_bp"]
    assert bp == 0.5
    lo, hi = 100 * np.exp(np.array([-bp, bp]) * 1e-4)
    for close, expected in (
        (lo, 0),
        (hi, 0),
        (np.nextafter(lo, 0), -1),
        (np.nextafter(hi, np.inf), 1),
        (100.0, 0),
    ):
        assert directions([100, close], bp).item() == expected
        assert directions([100, close], 0.0).item() == np.sign(close - 100)


def test_same_rule_for_truth_and_prediction_preserves_legacy_turns():
    truth = price_panel(np.full(512, 100.0))
    perturbed = truth.copy()
    perturbed[1::2] *= 1.000003
    m = metrics(score(truth, perturbed).sum(0))
    assert m["flat"] == 510 and m["false_flat"] == 0
    assert m["strict_quote_order"]["false_flat"] == 510
    swapped = metrics(score(perturbed, truth).sum(0))
    assert swapped["flat"] == 510 and swapped["peak"] == swapped["valley"] == 0
    assert (
        swapped["strict_quote_order"]["peak"]
        == swapped["strict_quote_order"]["valley"]
        == 255
    )
    assert m["four"] == 512 and m["close_mae_bp"] > 0
    assert metrics(score(truth, perturbed)[0])["flat_false_rate"] is None


def test_decision_uses_tolerant_turns_and_still_rejects_a_shift():
    # Real turns, flat and same-direction centers all occur in the far-distance band.
    close = np.resize([100.0, 100.0, 100.0, 101.0, 102.0, 100.0, 99.0, 100.0], 512)
    truth = price_panel(close)
    near = truth * np.where(np.arange(512) % 2, 1.000003, 0.999997)[:, None]
    later = truth[np.maximum(np.arange(512) - 1, 0)]
    flat = price_panel(np.full(512, 100.0))
    blocks = np.arange(8)

    def repeated(pred):
        return np.stack([score(truth, pred)] * len(blocks))

    ref = repeated(flat)
    scores = {
        k: ref for k in ("linear", "activity", "shuffle", "zero_wicks", "typical_wicks")
    }

    def verdict(pred):
        return decision(
            {**scores, "state": repeated(pred)},
            blocks,
            np.ones(8, bool),
            np.arange(8),
            4,
        )

    ok = verdict(near)
    assert ok["turn"] and ok["metrics"]["flat_false_rate"] == 0
    assert ok["metrics"]["strict_quote_order"]["flat_false_rate"] > 0.15
    assert not verdict(later)["turn"] and not verdict(flat)["turn"]


def test_reader_artifact_rejects_wrong_checkpoint_and_unbound_weights(tmp_path):
    path = tmp_path / "readers.pt"
    readers = {"state": torch.nn.Linear(2, 1)}
    save_reader_states(path, readers, "seed42")
    torch.testing.assert_close(
        load_reader_states(path, "seed42")["state"]["weight"], readers["state"].weight
    )
    with pytest.raises(ValueError, match="checkpoint"):
        load_reader_states(path, "seed43")
    torch.save({"state": readers["state"].state_dict()}, path)
    with pytest.raises(ValueError, match="checkpoint"):
        load_reader_states(path, "seed42")
