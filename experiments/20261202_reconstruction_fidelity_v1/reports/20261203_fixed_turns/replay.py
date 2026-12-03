"""Count directions in the four preselected plots using raw truth and rounding bounds."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import tarfile
from xml.etree import ElementTree

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def series(svg, name):
    pts = []
    for line in ElementTree.fromstring(svg).iter("{http://www.w3.org/2000/svg}polyline"):
        if line.get("aria-label") == name:
            pts.extend([list(map(float, p.split(","))) for p in line.get("points").split()])
    xy = np.asarray(pts)
    assert xy.shape == (64, 2) and np.array_equal(xy[:, 0], 80 + 9 * np.arange(64))
    return -xy[:, 1]  # Higher price is drawn at smaller y.


def count_class(target, actual, predicted, window):
    result = Counter()
    for side, key in ((-1, "down"), (1, "up")):
        eligible = actual == side
        matched = (predicted == side) & eligible
        tied = (predicted == 0) & eligible
        assert int(eligible.sum()) == window[key]
        unknown_hits = window[key + "_hits"] - int(matched.sum())
        assert 0 <= unknown_hits <= int(tied.sum())
        known = int((matched & target).sum())
        result["n"] += int((eligible & target).sum())
        result["min_hits"] += known + max(0, unknown_hits - int((tied & ~target).sum()))
        result["max_hits"] += known + min(unknown_hits, int((tied & target).sum()))
    return result


def audit_full_support(cache, cases, manifest):
    """Count exact raw reversals and full 5-minute parents on the same scored history."""
    counts = Counter()
    cached = {}
    for case in cases:
        if case["true_eligible_slots"] != 64:
            continue
        sid = case["source"]
        if sid not in cached:
            arrays = {}
            for name in ("time", "1", "5", "segment"):
                key = f"s{sid:04d}/{name}.npy"
                assert sha(cache / key) == manifest[key]
                arrays[name] = np.load(cache / key, mmap_mode="r", allow_pickle=False)
            cached[sid] = arrays
        arrays = cached[sid]
        end = case["row"]
        start = end - 64
        minute = arrays["1"]["v"][start:end, :4]
        time = arrays["time"]
        assert time[end] == case["minute_start_shanghai"]
        assert np.isfinite(minute).all() and np.all(arrays["segment"][start:end] == arrays["segment"][end])
        direction = np.sign(np.diff(minute[:, 3])) * (np.diff(time[start:end]) == 1)
        prev = np.r_[0, direction[:-1]]
        counts["true_reversals"] += int((prev * direction < 0).sum())
        counts["continuations"] += int((prev * direction > 0).sum())
        counts["other_nonzero"] += int(((direction != 0) & (prev == 0)).sum())
        five = arrays["5"]
        in_range = (five["b"] < end) & (five["a"] >= start)
        for parent in five[in_range & (five["coverage"] == 1)]:
            a, b = int(parent["a"]), int(parent["b"])
            if b - a != 4 or time[b] - time[a] != 4 or not np.isfinite(parent["v"][:4]).all():
                continue
            rows = minute[a-start:b-start+1]
            reconstructed = [rows[0, 0], rows[:,1].max(), rows[:,2].min(), rows[-1, 3]]
            np.testing.assert_array_equal(parent["v"][:4], reconstructed)
            counts["five_minute_parent_queries_equal_raw_minute_aggregation"] += 1
        counts["complete_windows"] += 1
    assert counts["complete_windows"] == 119
    assert counts["true_reversals"] + counts["continuations"] + counts["other_nonzero"] == 6076
    return counts


def run(cache, archive):
    exp = Path(__file__).resolve().parents[2]
    panel = json.loads((exp / "configs/validation.json").read_text())
    assert sha(archive) == "607e010f0cef6c4486299e9274e20730a16054b4cf953dc4efc084be94a08b9f"
    assert sha(cache / "catalogue.json") == json.loads((exp / "configs/fit_scales.json").read_text())["catalogue"]
    manifest = json.loads((cache / "catalogue.json").read_text())["files"]
    result = {}
    with tarfile.open(archive) as t:
        for arm in ("P2", "P3"):
            for seed in (42, 43):
                model = f"{arm}-{seed}"
                prefix = f"runs/path64-{model}/monitor-5000/"
                scores = json.load(t.extractfile(prefix + "windows.json"))
                per_case = {}
                total = {k: Counter() for k in ("reversal","continuation","other","both_legs_of_turn")}
                for i in panel["plot_original_indices"]:
                    case = panel["cases"][i]
                    def arr(name):
                        key = f"s{case['source']:04d}/{name}.npy"
                        assert sha(cache / key) == manifest[key]
                        return np.load(cache / key, mmap_mode="r", allow_pickle=False)
                    end = case["row"]
                    times = arr("time")[end-64:end]
                    close = arr("1")["v"][end-64:end, 3]
                    assert case["true_eligible_slots"] == 64 and np.isfinite(close).all()
                    consecutive = np.diff(times) == 1
                    actual = np.sign(np.diff(close)).astype(int) * consecutive
                    prev = np.r_[0, actual[:-1]]
                    reversal = actual*prev < 0
                    continuation = actual*prev > 0
                    svg = t.extractfile(prefix + f"example-{i}.svg").read()
                    drawn_truth = series(svg, "真实收盘")
                    assert np.array_equal(np.sign(np.diff(drawn_truth)), np.sign(np.diff(close)))
                    predicted = np.sign(np.diff(series(svg, "模型重建"))).astype(int)
                    # If two y values round to the same pixel coordinate, either direction is possible.
                    groups = {"reversal":reversal, "continuation":continuation, "other":~(reversal | continuation)}
                    counts = {k:count_class(mask, actual, predicted, scores[i]["deployed"]) for k,mask in groups.items()}
                    previous_pred = np.r_[0, predicted[:-1]]
                    sure = (predicted == actual) & (previous_pred == prev)
                    possible = ((predicted == actual) | (predicted == 0)) & ((previous_pred == prev) | (previous_pred==0))
                    counts["both_legs_of_turn"] = Counter(n=int(reversal.sum()),
                            min_hits=int((reversal & sure).sum()), max_hits=int((reversal & possible).sum()))
                    for key in total:
                        total[key].update(counts[key])
                    assert sum(counts[k]["n"] for k in groups) == scores[i]["deployed"]["up"] + scores[i]["deployed"]["down"]
                    per_case[i] = counts
                result[model] = {"total":total,"per_panel_index":per_case}
    return {"archive_sha256":sha(archive),"examples":panel["plot_original_indices"],"step":5000,
            "full_panel_raw_support":audit_full_support(cache, panel["cases"], manifest),"runs":result}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.cache,args.archive), indent=2, allow_nan=False))
