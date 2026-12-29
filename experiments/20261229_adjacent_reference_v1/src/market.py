"""Training-era integer quotes only. No learned models, fits or development prices."""

import sys
import json
from pathlib import Path
import numpy as np
from checks import seal, ensure, ROOT, sha


def matrix(n):
    d = np.eye(4 * n)
    for i in range(1, n):
        d[4 * i : 4 * i + 4, 4 * i - 1] = -1
    return d


def windows(folder):
    for key, spec in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        f = folder / key
        ensure(f.stat().st_size == spec["bytes"] and sha(f) == spec["sha256"], key)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    for period in [1, 5, 15]:
        rows = [
            (p, c, i)
            for p, c, k, split, start, n in json.loads(
                (folder / "runs.json").read_text()
            )
            if k == period and split == "train"
            for i in range(start, start + n - 511, 512)
        ]
        ids = np.array([i for p, c, i in rows])
        ensure(
            len(ids) == {1: 39681, 5: 6101, 15: 1498}[period]
            and (np.diff(ids) >= 512).all(),
            "price coverage",
        )
        ensure(
            not set(p for p, c, i in rows).intersection({"lh", "IF", "sn", "OI", "SA"}),
            "excluded products",
        )
        yield period, rows, tape


def audit(period, rows, tape):
    parts = []
    exact = 0.0
    for batch in range(0, len(rows), 256):
        idx = np.asarray([i for p, c, i in rows[batch : batch + 256]])[
            :, None
        ] + np.arange(512)
        q = tape[idx, 1:]
        ensure(
            (q > 0).all()
            and (tape[idx, 0] < np.datetime64("2022-10-01", "m").astype(int)).all(),
            "time",
        )
        x = 1e4 * np.log(q / q[:, :1, :1])
        d = 1e4 * np.log(q / np.concatenate([q[:, :1, :1], q[:, :-1, 3:]], 1))
        s = ((x[:, :, 1] - x[:, :, 2]).sum(1) + np.abs(d[:, 1:, 0]).sum(1)) / 512
        s = np.where(s == 0, 1.0, s)

        def back(y):
            last = np.cumsum(y[:, :, 3], axis=1, dtype=np.float64)
            return y + np.pad(last[:, :-1, None], ((0, 0), (1, 0), (0, 0)))

        exact = max(exact, float(abs(back(d) - x).max()))
        # Only the local field is rounded. Integration is in FP64. The anchor is exact here.
        drift = abs(
            back((d / s[:, None, None]).astype(np.float32).astype(np.float64))
            * s[:, None, None]
            - x
        )
        step = d[:, 1:, 3]
        gap = d[:, 1:, 0]
        body = x[:, 1:, 3] - x[:, 1:, 0]
        inside = np.sign(x[:, 1:, 3] - x[:, 1:, 0]) != np.sign(step)
        parts.append(
            np.stack(
                [
                    (q[:, 1:, 0] != q[:, :-1, 3]).sum(1),
                    inside.sum(1),
                    ((body * step) < 0).sum(1),
                    (abs(gap)).sum(1),
                    abs(body).sum(1),
                    abs(step).sum(1),
                    drift.max((1, 2)),
                    np.sum(x * x, (1, 2)),
                    np.sum(d * d, (1, 2)),
                    (q[:, 1:, 0] == q[:, 1:, 3]).sum(1),
                    ((q[:, 1:, 0] == q[:, 1:, 3]) & (q[:, 1:, 0] != q[:, :-1, 3])).sum(
                        1
                    ),
                    ((tape[idx[:, 1:], 0] - tape[idx[:, :-1], 0]) > period).sum(1),
                ],
                1,
            )
        )
    v = np.concatenate(parts)
    ensure(exact < 1e-6, "algebra")

    def agg(t):
        b = t.sum(0)
        n = len(t) * 511
        return dict(
            windows=len(t),
            adjacent=n,
            gap=b[0] / n,
            sign_change=b[1] / n,
            opposite=b[2] / n,
            gap_mass_fraction=b[3] / (b[3] + b[4]),
            flat_body=b[9] / n,
            flat_body_changed=b[10] / n,
            breaks=b[11] / n,
            coordinate_rms_ratio=float(np.sqrt(b[7] / b[8])),
            max_rounded_bp=t[:, 6].max(),
        )

    products = np.array([p for p, c, i in rows])
    return dict(
        total=agg(v),
        by_product={p: agg(v[products == p]) for p in np.unique(products)},
        double_roundtrip_bp=exact,
    )


if __name__ == "__main__":
    result = {"release": seal(), "periods": {}}
    for period, rows, tape in windows(Path(sys.argv[1])):
        result["periods"][period] = audit(period, rows, tape)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
