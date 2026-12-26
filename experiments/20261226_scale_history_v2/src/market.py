"""Only price arithmetic on training months. No neural imports, no embeddings."""

from pathlib import Path
import hashlib
import json
import argparse
import numpy as np

N = 512


def distances(q):
    # q is log prices times 10,000. No invented gap to a bar outside the record.
    d = (q[:, :, 1] - q[:, :, 2]).copy()
    d[:, 1:] += abs(q[:, 1:, 0] - q[:, :-1, 3])
    inc = np.diff(q[:, :, 3], axis=1, prepend=q[:, :1, 0])
    if (d < 0).any() or (abs(inc) > d + 1e-7).any():
        raise ValueError("bad activity")
    return d[:, ::-1].cumsum(1), inc[:, ::-1].cumsum(1)


def locate(d, r, b):
    # b is a positive in-record budget, one per row.
    if not ((b > 0) & (b <= d[:, -1])).all():
        raise ValueError("unsupported")
    k = 1 + (d < b[:, None]).sum(1)
    ref = np.ceil(N * b / d[:, -1] - 1e-10).astype(int).clip(1, N)
    h = np.arange(len(k))
    true = r[h, k - 1]
    base = r[h, ref - 1]
    return np.column_stack([k, ref, abs(k - ref), abs(true - base), true, base])


def describe(v):
    if not len(v):
        return {"n": 0}
    return dict(
        n=len(v),
        p50_bars=float(np.median(v[:, 0])),
        p10_90_bars=np.quantile(v[:, 0], [0.1, 0.9]).tolist(),
        p50_uniform_shift=float(np.median(v[:, 2])),
        p90_uniform_shift=float(np.quantile(v[:, 2], 0.9)),
        p50_uniform_price_gap_bp=float(np.median(v[:, 3])),
        mae_uniform_bp=float(v[:, 3].mean()),
        p90_uniform_price_gap_bp=float(np.quantile(v[:, 3], 0.9)),
        sign_flip_fraction=float((v[:, 4] * v[:, 5] < 0).mean()),
    )


def screen(path):
    specs = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/tape.json").read_text()
    )
    for name, ref in specs["files"].items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != ref["sha256"]:
                raise ValueError(name)
    tape = np.memmap(path / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    runs = json.loads((path / "runs.json").read_text())
    result = {}
    for period, count in [(1, 39681), (5, 6101), (15, 1498)]:
        starts = [
            i
            for _, _, k, split, j, n in runs
            if k == period and split == "train"
            for i in range(j, j + n + 1 - N, N)
        ]
        if len(starts) != count or (np.diff(starts) < N).any():
            raise ValueError((period, len(starts)))
        half, absolute, scales = [], [], []
        for start in range(0, count, 512):
            rec = tape[np.array(starts[start : start + 512])[:, None] + np.arange(N)]
            if (rec[:, :, 0] >= np.datetime64("2022-10-01", "m").astype(int)).any():
                raise ValueError("partition")
            x = 1e4 * np.log(rec[:, :, 1:] / rec[:, :1, 1:2])
            d, r = distances(x)
            total = d[:, -1]
            scales.extend(total / N)
            good = total > 0
            half.append(locate(d[good], r[good], total[good] * 0.5))
            good = total >= 100
            absolute.append(locate(d[good], r[good], np.full(int(good.sum()), 100.0)))
        result[period] = dict(
            windows=count,
            zero_mass=scales.count(0.0),
            scale_p10_50_90_bp=np.quantile(scales, [0.1, 0.5, 0.9]).tolist(),
            half=describe(np.concatenate(half)),
            absolute_100bp=describe(np.concatenate(absolute)),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    print(json.dumps(screen(parser.parse_args().inputs), indent=2, allow_nan=False))
