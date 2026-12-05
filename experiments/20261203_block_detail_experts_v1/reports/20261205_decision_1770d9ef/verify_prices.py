"""Verify the downloaded decision and naked prices. No checkpoint is required."""
from pathlib import Path
import gzip
import hashlib
import json
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
sys.path.insert(0, str(EXP))
from src.scoring import block_metrics, judgement, metrics, verdict

RAW = Path("/Users/bardan/private/tqdata_2015")


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(got, expected):
    if isinstance(expected, dict):
        assert expected.keys() == got.keys()
        for k, v in expected.items():
            equal(got[k], v)
    else:
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)


def calls(close, wall):
    # +1 for a local high, -1 for a local low. Time gaps and flats break a turn.
    center = close[:, 1:-1]
    high = (center > close[:, :-2]) & (center > close[:, 2:])
    low = (center < close[:, :-2]) & (center < close[:, 2:])
    valid = (wall[:, 2:] - wall[:, 1:-1] == 1) & (wall[:, 1:-1] - wall[:, :-2] == 1)
    return (high.astype(int) - low.astype(int)) * valid


def run():
    result = read(HERE / "expert-decision.json")
    conf = EXP / "configs"
    design = read(conf / "design.json")
    panel = read(conf / "panels.json.gz")
    snapshot = read(conf / "snapshot.json.gz")["files"]
    release = read(EXP / "release.json")
    assert sha(EXP / "release.json") == result["release"]["release_sha256"]
    for file, expected in release["files"].items():
        assert sha(EXP / file) == expected
    assert sha(conf / "panels.json.gz") == result["panel_sha256"]
    prices = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / "runs" / HERE.name / "expert-prices.npz"
    assert prices.stat().st_size == result["prices"]["bytes"] and sha(prices) == result["prices"]["sha256"]
    with np.load(prices, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}
    source, row, week = (a[k] for k in ("source", "row", "week"))
    np.testing.assert_array_equal(np.column_stack([source, row, week]), panel["decision"])
    assert len(set(zip(source, row))) == design["expected_support"]["windows"]
    truth, wall, ends = (a[k] for k in ("truth", "wall", "endpoint_minute"))
    unique_minutes = set()
    for sid in np.unique(source):
        rec = snapshot[sid]
        p = RAW / rec["path"]
        assert rec["id"] == sid and sha(p) == rec["sha256"]
        table = pq.read_table(p, columns=["datetime_nano", "open", "high", "low", "close"])
        t = table["datetime_nano"].to_numpy() // 60_000_000_000 + 480
        ohlc = np.stack([table[k].to_numpy() for k in ("open", "high", "low", "close")], axis=1)
        for i in np.flatnonzero(source == sid):
            times = ends[i] + wall[i].astype(np.int64)
            indices = np.searchsorted(t, times)
            np.testing.assert_array_equal(t[indices], times)
            np.testing.assert_array_equal(ohlc[indices], truth[i])
            assert t[np.searchsorted(t, ends[i])] == ends[i]
            assert ohlc[np.searchsorted(t, ends[i]), 3] == a["anchor"][i]
            assert panel["tick_by_source"][str(sid)] == a["tick"][i]
            unique_minutes.update((rec["contract"], int(v)) for v in times)
    inner = np.arange(62) // 16 == (np.arange(62) + 2) // 16
    actual = calls(truth[:, :, 3], wall)[:, inner]
    outcomes, financial, pairs, decomposition = {}, {}, {}, {}
    for name, d in result["details"].items():
        assert d["updates_per_run"] == design["steps"]
        assert all(result["packages"][name][m]["restored_scores_match"] for m in ("fixed", "gated"))
        scores, marks = {}, {}
        for mode in ("parent", "fixed", "gated", "static-gate"):
            values = a[name + "-" + mode]
            score = metrics(values, truth, wall, a["anchor"], a["tick"], week, design)
            score.update(block_metrics(values, truth, wall, week))
            if mode == "static-gate":
                expected = d["scores"]["gated"]["static_gate_post"]
            else:
                saved = d["parent"] if mode == "parent" else d["scores"][mode]
                scores[mode] = {**saved, "post": score}
                expected = saved["post"]
            equal(score, expected)
            if mode in ("gated", "fixed"):
                g = a[name + "-" + mode + "-gate"]
                gs = d["scores"][mode]["gate"]
                for key, v in [("mean", g.mean()), ("std", g.std()), ("quantiles", np.quantile(g,[0.1,0.5,0.9])), ("mean_by_block_old_to_new", g.mean(0))]:
                    equal(v, gs[key])
                if mode == "fixed":
                    assert np.all(g == 0.5)
            pred = calls(values[:, :, 3], wall)[:, inner]
            hits = (pred == actual) & (actual != 0)
            false = (pred != actual) & (pred != 0)
            assert int(hits.sum()) == score["interior"]["hits"] and int(false.sum()) == score["interior"]["false"]
            marks[mode] = hits, false
            financial[name + "-" + mode] = {k: score[k] for k in ("level_rmse_bp","direction","correlation","price_mae","span_fraction")}
            error = (1e4 * np.log(values[:, :, 3] / truth[:, :, 3])).reshape(-1, 16)
            level = error.mean(axis=1, keepdims=True)
            level_mse = float(np.mean(level ** 2))
            detail_mse = float(np.mean((error - level) ** 2))
            total_mse = float(np.mean(error ** 2))
            equal(total_mse, level_mse + detail_mse)
            decomposition[name + "-" + mode] = dict(total=total_mse, level=level_mse, within_block=detail_mse)
        for candidate, ref in [("fixed","parent"), ("gated","fixed"), ("gated","static-gate")]:
            h, f = marks[candidate]
            old, of = marks[ref]
            pairs[name+"-"+candidate+"-vs-"+ref] = dict(new_hits=int((h & ~old).sum()),lost_hits=int((old & ~h).sum()),net_false=int(f.sum()-of.sum()))
        outcomes[name] = judgement(scores["fixed"], scores["gated"], scores["parent"], design)
    for k, v in verdict(outcomes, design).items():
        assert result[k] == v
    calendar = (ends[:, None] + wall.astype(np.int64)).ravel().astype("datetime64[m]")
    check = dict(decision=result["decision"],receipt_sha256=sha(HERE/"expert-decision.json"),prices_sha256=sha(prices),release=result["release"],windows=len(ends),window_bar_count=int(len(ends)*64),unique_contract_minutes=len(unique_minutes),verified_raw_parquets=len(set(source)),products=sorted({snapshot[s]["product"] for s in source}),first_minute_beijing=str(calendar.min()),last_minute_beijing=str(calendar.max()),evaluated_price_panels=8,prices=financial,paired_interior_events=pairs,close_log_mse_bp_squared=decomposition,off_instance_weight_archive_checks=0)
    (HERE/"verification.json").write_text(json.dumps(check,ensure_ascii=False,indent=2)+"\n")
    print({k:v for k,v in check.items() if k not in ("prices","products")})
    print("products",len(check["products"]))

if __name__ == "__main__":
    run()
