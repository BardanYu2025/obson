"""Exercise the complete scoring path with invented prices and synthetic labels."""

import numpy as np
import torch
from src import evaluate, identity, metrics
from src.data import DT
from src.encoding import batch
from src.train import Pair


def test_terminal_scores(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    n = 512
    bars = np.zeros(n * 1023, dtype=DT)
    rng = np.random.default_rng(381)
    price = 100000 + rng.integers(-4, 5, len(bars)).cumsum()
    bars["x"][:, :4] = np.stack([price, price + 8, price - 8, price], 1)
    bars["m"] = np.arange(len(bars))

    def panel(m, origin):
        i = np.arange(m)
        kinds = i % 4
        signed = np.tile([1, -1, 0, 0], m // 4)
        group = np.tile([1, -1], m // 2)
        truth = np.stack(
            [
                kinds,
                np.where(kinds == 0, 59, 1),
                np.select([kinds < 2, kinds == 2], [59, 1], 4),
            ],
            1,
        )
        return dict(
            offset=(origin + i) * 1023,
            product=np.where(i // 2 % 2 == 0, "a", "b"),
            block=i // 4,
            **{"1": truth, "-1": truth},
            rank1=group,
            **{"rank-1": group},
            repeated=group,
            starts=i % 407,
            old=np.column_stack([group, group, group]),
            delta=signed,
        )

    main = panel(108, 224)
    frames = {
        ("calibration", 1): panel(64, 128),
        ("development", 1): main,
        ("development", 5): panel(12, 360),
        ("development", 15): panel(12, 390),
    }
    order = {
        (kind, j): dict(ix=np.arange(a, a + 8) * 1023, y=np.tile([-1, 1], 4))
        for kind, a in [("calibration", 420), ("development", 436)]
        for j in (1, 2)
    }
    for i in np.arange(416, 450) * 1023:
        bars["x"][i + 255, :4] = bars["x"][i + 254, :4]
        sign = -1 if i % 2 == 0 else 1
        bars["x"][i + 254, 1:3] += sign
    baseline = dict(
        auc=0.5, block_credit=[1.0] * 27, count=[2.0] * 27, p10=0.5, cells=54
    )
    monkeypatch.setitem(
        identity.SOURCE,
        "strong",
        {s: dict(fixed={"toy": baseline}, known=0.5) for s in ("1", "-1")},
    )
    monkeypatch.setitem(identity.CFG, "updates", 1)
    device = torch.device("cpu")
    pair = Pair(43, device, 0.3)
    pair.advance(batch(bars, np.arange(96) * 1023, 0, device), audit=True)
    folder = tmp_path / "seed-43"
    review = tmp_path / "review"
    result = evaluate.evaluate(pair, bars, frames, order, folder, review)
    assert set(result["groups"]) == {"initial", "control", "example"}
    assert result == identity.read(review / "score-43.json")
    assert metrics.reload_bank(folder / "control-development-1.npz")["whole"].shape == (
        108,
        256,
    )
    for group in result["groups"].values():
        assert group["search"]["1"]["address"]["cells"] == 54
        assert group["swap"]["high"]["n"] == 8
        assert set(group["legacy"]) == {"1", "5", "15"}
