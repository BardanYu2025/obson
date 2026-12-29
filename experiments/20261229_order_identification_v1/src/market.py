"""Arithmetic on training-era prices. No torch or real networks."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from checks import ROOT, seal, sha
from forward import forecast
from order import arms, crossed, describe, fact, grade, legacy


def windows(folder):
    for f, v in json.loads((ROOT / "configs/tape.json").read_text())["files"].items():
        assert sha(folder / f) == v["sha256"]
    tape = np.memmap(folder / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    ref = json.loads((ROOT / "configs/windows.json").read_text())
    pick = {"write": [], "read": []}
    cut = np.datetime64("2021-01-01", "m").astype(int)
    limit = np.datetime64("2022-10-01", "m").astype(int)
    for p, c, k, s, i, m in json.loads((folder / "runs.json").read_text()):
        if (
            s != "train"
            or k != 1
            or p in ("AP", "IM", "SR", "au", "eg", "jd", "nr", "sc")
        ):
            continue
        for j in range(i, i + m - 511, 512):
            assert tape[j + 511, 0] < limit
            if tape[j + 511, 0] < cut:
                key = "write"
            elif tape[j, 0] >= cut:
                key = "read"
            else:
                continue
            pick[key].append((p, c, j, i + m))
    data = []
    for name, rows in pick.items():
        ids = [r[:3] for r in rows]
        digest = hashlib.sha256(
            json.dumps(
                ids, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        assert ref[name] == dict(n=len(ids), addresses=digest)
        index = np.array([i for _, _, i in ids])
        assert (np.diff(index) >= 512).all()
        start, end = tape[index, 0], tape[index + 511, 0]
        cal = (np.asarray([v[0] for v in ids]), start, end)
        quotes = tape[index[:, None] + np.arange(512), 1:]
        assert quotes.min() > 0
        data.append(
            dict(
                index=index,
                stop=np.array([v[3] for v in rows]),
                calendar=cal,
                log=1e4 * np.log(quotes / 1e4),
            )
        )
    return tape, data


def market(data, seed):
    x, calendar = data["log"], data["calendar"]
    crossed_rows = []
    standard = []
    keep = []
    for n in (96, 192, 384):
        f, code = arms(x, n)
        y = fact(x, n)
        ids = crossed(code, y, seed + n, calendar)
        stats = grade(f, y, ids, calendar)
        print(seed, n, "crosses", len(ids), flush=True)
        crossed_rows.append(stats)
        standard.append(legacy(calendar, f, y))
        keep.append({k: f[k] for k in ("old", "level", "nested", "ramp")})
    summary = describe(crossed_rows)
    gates = {}
    if summary["support"]:
        v = summary["scores"]
        positive = v["body_only"]["single"] >= 0.55 and v["body_only"]["both"] > 0.25
        for key in ("old", "level", "nested"):
            a = v[key]
            legacy_gain = np.mean(
                [
                    s["same"]["scores"][key]["single"]
                    - s["same"]["scores"]["old"]["single"]
                    for s in standard
                ]
            )
            checks = dict(
                positive=positive,
                all_spans=a["min_span"] > 0.5,
                single=a["single"] >= 0.55,
                both=a["both"] > 0.25,
                over_simple=a["single"] - v["continuous"]["single"] >= 0.02,
                leave_product=a["leave_one_product"] > 0.5,
                legacy=legacy_gain >= -0.02,
                over_old=(key == "old" or a["single"] - v["old"]["single"] >= 0.02),
            )
            gates[key] = {k: bool(b) for k, b in checks.items()}
    return dict(
        crossed=crossed_rows, standard=standard, summary=summary, checks=gates
    ), keep


if __name__ == "__main__":
    release = seal()
    tape, data = windows(Path(sys.argv[1]))
    result = {"release": release}
    stored = []
    for i, label in enumerate(["early", "late"]):
        result[label], f = market(data[i], 28900 + 1000 * i)
        stored.append(f)
    result["eligible_targets"] = [
        k
        for k in ("old", "level", "nested")
        if all(
            k in result[z]["checks"] and all(result[z]["checks"][k].values())
            for z in ["early", "late"]
        )
    ]
    with (ROOT / "runs" / "market.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    ahead = forecast(tape, *data, stored)
    with (ROOT / "runs" / "signals.json").open("x") as f:
        json.dump(dict(release=release, forecast=ahead), f, indent=2, allow_nan=False)
