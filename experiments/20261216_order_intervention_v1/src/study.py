"""Factual eligibility only. No network or checkpoint is loaded."""

import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "configs/plan.json").read_text())
SRC = json.loads((ROOT / "configs/source.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(cache):
    release = ROOT / "release.json"
    spec = json.loads(release.read_text())
    if spec["id"] != ROOT.name:
        raise ValueError("release")
    for base, files in ((ROOT, spec["files"]), (cache, SRC["cache"])):
        for path, expected in files.items():
            if digest(base / path) != expected:
                raise ValueError(path)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    rev = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    for path in ["release.json", *spec["files"]]:
        if (
            git("show", f"{rev}:experiments/{ROOT.name}/{path}")
            != (ROOT / path).read_bytes()
        ):
            raise ValueError("unclean release")
    git("merge-base", "--is-ancestor", rev, "refs/remotes/origin/codex/babel-next")
    return {"commit": rev, "sha256": digest(release), "numpy": np.__version__}


def timeline(runs, bars, p, part):
    if part not in ["train", "development", "calibration"]:
        raise ValueError("split")
    width = P["days"][P["periods"].index(p)] * 1440
    choices = defaultdict(list)
    count = starts = 0
    for product, contract, period, split, i, n in runs:
        if period != p or split != part or n < 1023:
            continue
        if product in P["products_excluded"]:
            raise ValueError("held market")
        count += n // 1023
        starts += n - 1022
        stamps = bars["m"][i : i + n].astype("i8")
        if np.any(np.diff(stamps) < p):
            raise ValueError("sequence")
        # Require the entire parent including the last bar in the same market block.
        block = stamps // width
        cuts = np.r_[0, np.flatnonzero(np.diff(block)) + 1, n]
        for a, b in zip(cuts, cuts[1:]):
            for k in range(int(a), int(b) - 1022, 1023):
                left = int(stamps[k])
                right = int(stamps[k + 1022]) + p - 1
                if right // width == left // width:
                    choices[product].append((right, left, i + k, k % 4))
    parents = []
    for pr in sorted(choices):
        expiry = -1
        for end, start, row, phase in sorted(choices[pr]):
            if start > expiry:
                parents.append((pr, start // width, row, phase))
                expiry = end
    return parents, dict(segment_count=count, all_starts=starts, parents=len(parents))


def prices(bars, idx):
    v = bars["x"][idx][..., :4]
    scaled = np.rint(v * P["precision"])
    if (
        not np.isfinite(v).all()
        or np.max(np.abs(scaled / P["precision"] - v)) > 1e-7
        or scaled.min() <= 0
        or scaled.max() > 10**12
    ):
        raise ValueError("quote precision")
    return scaled.astype("i8")


def swap(x, field):
    if field not in (1, 2):
        raise ValueError("field")
    variant = x.copy()
    variant[:, :, field] = x[:, ::-1, field]
    o, h, low, c = variant.transpose(2, 0, 1)
    good = ((h >= np.maximum(o, c)) & (low <= np.minimum(o, c)) & (h > low)).all(1)
    return variant, good & (x[:, 0, field] != x[:, 1, field])


def support(bars, parents, field):
    if not parents:
        return {"count": 0}
    i = np.array([j for pr, block, j, phase in parents])
    x = prices(bars, i[:, None] + np.array(P["positions"]) - 1)
    alt, valid = swap(x, field)
    if not np.array_equal(swap(alt, field)[0], x):
        raise ValueError("not reversible")
    signed = x[valid, 0, field] - x[valid, 1, field]
    return dict(
        count=len(signed),
        parents=len(i),
        first_larger=int((signed > 0).sum()),
        products=len(set(parents[k][0] for k in np.flatnonzero(valid))),
        blocks=len(set(parents[k][1] for k in np.flatnonzero(valid))),
        addresses=hashlib.sha256(i[valid].astype("<i8").tobytes()).hexdigest(),
    )


def main(cache):
    info = identity(cache)
    runs = json.loads((cache / "catalog.json").read_text())["runs"]
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    data = dict(identity=info, periods={})
    for p in P["periods"]:
        result = {}
        for part in ("calibration", "development"):
            parents = timeline(runs, bars, p, part)[0]
            result[part] = {
                k: support(bars, parents, f) for k, f in [("high", 1), ("low", 2)]
            }
        data["periods"][p] = result
    d = data["periods"][1]
    data["enough_for_diagnostic"] = all(
        d["calibration"][k]["count"] >= P["calibration_min"]
        and v["count"] >= P["development_min"]
        and v["blocks"] >= P["blocks_min"]
        and v["products"] >= P["products_min"]
        for k, v in d["development"].items()
    )
    print(d, data["enough_for_diagnostic"])
    out = ROOT / "runs" / "screen"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "result.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
