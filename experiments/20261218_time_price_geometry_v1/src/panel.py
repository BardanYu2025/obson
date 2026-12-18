"""No torch, no fitted weights. Use training quotes only. No holding-out exceptions."""

from pathlib import Path
import hashlib
import json
import sys
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def get():
    c = json.loads((ROOT / "configs/source.json").read_text())
    base = ROOT.parents[1] / c["base"]
    for name, sha in c["cache"].items():
        with (base / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    data = json.loads((base / "catalog.json").read_text())
    assert data["inputs"] == c["inputs"] and data["design"] == c["design"]
    a = np.memmap(base / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)])
    rows = defaultdict(list)
    for pr, contract, period, split, start, n in data["runs"]:
        if split != "train" or period != 1:
            continue
        assert pr not in ("IF", "OI", "SA", "sn", "lh")
        for i in range(start, start + n - 512, 513):
            first, last = int(a["m"][i]), int(a["m"][i + 512])
            if first // 40320 == last // 40320:
                rows[pr].append((last, first, i))
    keep = []
    for pr in sorted(rows):
        end = -1
        for last, first, i in sorted(rows[pr]):
            if first > end:
                keep.append((i, pr, first // 40320))
                end = last
    return a, keep


def summarise(data):
    return {
        str(k): float(v)
        for k, v in zip(
            (0, 25, 50, 75, 95, 99, 100),
            np.percentile(data, (0, 25, 50, 75, 95, 99, 100)),
            strict=True,
        )
    }


def test():
    bars, keep = get()
    idx, product, block = map(np.asarray, zip(*keep))
    products = np.unique(product)

    def qrows(ids):
        return bars["x"][ids[:, None] + np.arange(1, 513), :4]

    a = np.concatenate(
        [
            np.log(qrows(ids)[:, :, 1] / qrows(ids)[:, :, 2]).mean(1)
            for ids in np.array_split(idx, 64)
        ]
    )
    scale = np.array([np.median(a[product == p]) for p in products])
    assert np.all(scale > 0)
    sig = scale[np.searchsorted(products, product)]
    result = defaultdict(list)
    for ix in np.array_split(np.arange(len(idx)), 64):
        q = qrows(idx[ix])
        assert (
            (q > 0).all()
            and (q[:, :, 1] >= q[:, :, [0, 3]].max(-1)).all()
            and (q[:, :, 2] <= q[:, :, [0, 3]].min(-1)).all()
        )
        x = np.log(q / q[:, :1, :1]) / sig[ix, None, None]
        c = x[:, :, 3]
        close = q[:, :, 3]
        result["full_path_range"].append(np.ptp(c, axis=1))
        result["direction_early_late"].append(
            np.sign(q[:, -128:, 1].max(1) - q[:, :128, 1].max(1))
        )
        # last close nearest relative to the two far quarters (no ties awarded).
        dp = np.abs(c[:, -1:] - c[:, :256])
        result["first_or_second"].append(
            np.sign(dp[:, :128].min(1) - dp[:, 128:].min(1))
        )
        result["remote"].append(dp.min(1))
        result["zero_diff"].append((close[:, 1:] == close[:, :-1]).mean(1))
        half = x.astype("f2").astype("f8")

        def turn(v):
            return np.diff(v, axis=1)[:, 1:] * np.diff(v, axis=1)[:, :-1] < 0

        result["raw_half_turn_disagreement"].append(
            (turn(half[:, :, 3]) != turn(close)).mean(1)
        )
        # Both remote quarters have fixed 128 addresses. Test whether each explicit
        # price-only term ranks the more distant of the two higher. No neural scores.
        a, b = np.split(dp, 2, axis=1)
        for s in (1.5, 6.0):
            for name, fn in [
                ("rot", lambda d: np.cos(d / s) - 1),
                ("gauss", lambda d: -0.5 * (d / s) ** 2),
            ]:
                wrong = (fn(a) - fn(b)) * (a - b) > 0
                result[name + str(s)].append(wrong.sum(1))
            result["pairs" + str(s)].append((a != b).sum(1))
            g = np.exp(-0.5 * ((c - c[:, -1:]) / s) ** 2)
            result["participation" + str(s)].append(g.sum(1) ** 2 / (g * g).sum(1))
    v = {k: np.concatenate(vs) for k, vs in result.items()}
    out = {
        "training": len(idx),
        "products": len(products),
        "blocks": len(np.unique(block)),
        "address_sha256": hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
        "range_by_avg_bar": summarise(v["full_path_range"]),
        "median_scale_bp": summarise(scale * 10000),
        "flat_step_fraction": float(v["zero_diff"].mean()),
        "fp16_raw_turn_disagreement": float(v["raw_half_turn_disagreement"].mean()),
        "coords": {},
    }
    for s in ("1.5", "6.0"):
        n = int(v["pairs" + s].sum())
        out["coords"][s] = dict(
            pairs=n,
            reversal_cos=int(v["rot" + s].sum()),
            reversal_dist=int(v["gauss" + s].sum()),
            inverse_participation_count=summarise(v["participation" + s]),
        )
    for key in ("first_or_second", "direction_early_late"):
        y = v[key]
        blocks, sizes = np.unique(block[y != 0], return_counts=True)
        out[key] = dict(
            counts=np.bincount(y.astype("i8") + 1, minlength=3).tolist(),
            both=sum(
                int(np.unique(y[(product == p) & (y != 0)]).size == 2) for p in products
            ),
            blocks=len(blocks),
            effective=float(sizes.sum() ** 2 / (sizes @ sizes)),
        )
    return out


if __name__ == "__main__":
    with open(sys.argv[1], "x") as f:
        json.dump(test(), f, indent=2, allow_nan=False)
