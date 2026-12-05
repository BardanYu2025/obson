"""CPU arithmetic only. Inspect the fixed P3 outputs and the pre-encoder inputs."""
from pathlib import Path
import gzip
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
sys.path.insert(0, str(EXP))
from src.common import digest
from src.dataset import Corpus
from src.views import sample

SOURCE = "20261205_decision_1770d9ef"


def turn_counts(pred, truth, offsets):
    valid = np.diff(offsets, axis=1) == 1
    block = np.arange(62) // 16 == (np.arange(62) + 2) // 16

    def turns(close):
        moves = np.sign(np.diff(close, axis=1)) * valid
        return np.where(moves[:, :-1] * moves[:, 1:] < 0, moves[:, :-1], 0)[:, block]

    true, calls = turns(truth), turns(pred)
    hit = (true != 0) & (calls == true)
    return {"true": int(np.count_nonzero(true)), "hit": int(hit.sum()),
            "false": int(np.count_nonzero(calls) - hit.sum())}


def endpoint_score(panel, truth, tick, offsets):
    good = np.abs(panel - truth) <= tick
    return {"bars": int(good.shape[0] * good.shape[1]),
            "all_four_within_one_tick": int(good.all(axis=2).sum()),
            "individual_fields_within_one_tick": good.sum((0, 1)).tolist(),
            "interior_turns": turn_counts(panel[:, :, 3], truth[:, :, 3], offsets)}


def invert_inputs(corpus, scales, data):
    result = np.full_like(data["truth"], np.nan)
    for i, (sid, end) in enumerate(zip(data["source"], data["row"])):
        item = sample(corpus.shard(int(sid)), int(end), scales)
        idx = np.flatnonzero((item.period == 0) & (item.age >= 1) & (item.age <= 64))
        np.testing.assert_array_equal(item.age[idx], np.arange(64, 0, -1))
        np.testing.assert_array_equal(item.geom[idx, 3], data["wall"][i])
        assert item.anchor == data["anchor"][i]
        # visible_close is calculated by following the visible open/close ratios
        # from the public endpoint anchor, using the same bar start/end addresses.
        close = item.visible_close[idx]
        x = item.x[idx]
        fields = x[:, :9].astype(float) * scales["x_sd"][0] + scales["x_mu"][0]
        shape = fields[:, 1:4] * np.exp(fields[:, 8:9])
        body, upper, lower = shape.T
        opening = close - body
        high = np.maximum(opening, close) + upper
        low = np.minimum(opening, close) - lower
        visible = x[:, [10, 11, 12, 17]].all(axis=1) & np.isfinite(close)
        prices = item.anchor * np.exp(np.stack([opening, high, low, close], axis=1))
        result[i, visible] = prices[visible]
    return result


def main():
    ref = json.loads((EXP / "reports" / SOURCE / "expert-decision.json").read_bytes())
    source = EXP / "runs" / SOURCE / "expert-prices.npz"
    assert digest(source) == ref["prices"]["sha256"]
    assert digest(EXP / "release.json") == ref["release"]["release_sha256"]
    panels = EXP / "configs/panels.json.gz"
    assert digest(panels) == ref["panel_sha256"]
    with np.load(source, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    with gzip.open(panels, "rt") as stream:
        addresses = json.load(stream)["decision"]
    np.testing.assert_array_equal(addresses, np.stack([data[k] for k in ("source", "row", "week")], axis=1))
    truth, wall = data["truth"], data["wall"]
    anchor, tick = (data[k][:, None, None] for k in ("anchor", "tick"))
    stats = json.loads((EXP / "configs/fit_scales.json").read_bytes())
    scales = {k: np.array(v) for k, v in stats["scales"].items()}
    cache = EXP.parent / "20261202_state_allocation_v6/runs/route_audit_20261202"
    assert digest(cache / "catalogue.json") == stats["catalogue"]
    catalogue = json.loads((cache / "catalogue.json").read_bytes())
    for sid in np.unique(data["source"]):
        name = f"s{sid:04d}"
        for field in ("time", "flags", "trade_day", "segment", "1", "5", "15", "60"):
            rel = name + "/" + field + ".npy"
            assert digest(cache / rel) == catalogue["files"][rel]
    before = invert_inputs(Corpus(cache), scales, data)
    # Quote using the contract's public tick. Store 4 float32 tick offsets per minute.
    # Missing input evidence remains missing and counts as a failed bar.
    codes = np.rint((before - anchor) / tick).astype(np.float32)
    decoded = anchor + codes.astype(np.float64) * tick
    raw_verified = np.isfinite(before).all(2)
    report = dict(source_sha256=digest(source), release_sha256=digest(EXP / "release.json"),
                  price_panel_shape=list(truth.shape), used_input_shards=int(len(set(data["source"]))),
                  visible_input_bar_count=int(raw_verified.sum()),
                  pre_encoder_input_max_error_ticks=float(np.nanmax(np.abs(before-truth)/tick)),
                  explicit_code_width=64*4,
                  explicit_code_four_quotes_equal_to_grid_tolerance=int((np.abs(decoded-truth)/tick < 1e-7).all(2).sum()),
                  explicit_code_score=endpoint_score(decoded, truth, tick, wall),fixed={})
    for name in ("P3-42", "P3-43"):
        pred = data[name + "-fixed"]
        ratio = truth[:, :, 3:4] / pred[:, :, 3:4]
        level = np.log(ratio).reshape(-1, 4, 16, 1).mean(axis=2)
        level_only = pred * np.exp(np.repeat(level, 16, axis=1))
        given_close = pred * ratio
        given_close[:, :, 3] = truth[:, :, 3]
        given_shape = truth / ratio
        given_shape[:, :, 3] = pred[:, :, 3]
        tests = {"observed": pred, "supply_true_block_log_mean_only": level_only,
                 "supply_true_close_keep_predicted_log_candle_shape": given_close,
                 "supply_true_log_candle_shape_keep_predicted_close": given_shape}
        report["fixed"][name] = {k: endpoint_score(v, truth, tick, wall) for k, v in tests.items()}
        assert report["fixed"][name]["observed"]["interior_turns"]["hit"] == ref["details"][name]["scores"]["fixed"]["post"]["interior"]["hits"]
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k != "fixed"}, ensure_ascii=False))

if __name__ == "__main__":
    main()
