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


def test():
    import zlib

    bars, keep = get()
    sizes = []
    total = tie = turn_err = direction_err = exact = 0
    address = hashlib.sha256(
        np.array([x[0] for x in keep], dtype="<i8").tobytes()
    ).hexdigest()
    assert address == "6c95cf2141118254e09845037ced5f39dd54fe7d854c09743749acd597274a8d"
    for i, _, _ in keep:
        q = bars["x"][i + 1 : i + 513, :4]
        # An explicit independent reference, every OHLC bit counted.
        raw = q.astype("<f8", copy=False).tobytes()
        pack = zlib.compress(raw, level=1)
        assert zlib.decompress(pack) == raw
        sizes.append(len(pack))
        exact += 1
        close = q[:, 3]
        code = np.log(q / q[0, 0]).astype("<f4").tobytes()
        read = np.frombuffer(code, dtype="<f4").reshape(512, 4)[:, 3].astype("<f8")
        truth = np.sign(np.diff(close))
        got = np.sign(np.diff(read))
        total += len(truth)
        tie += int((truth == 0).sum())
        turn_err += int(
            np.count_nonzero((truth[1:] * truth[:-1] < 0) != (got[1:] * got[:-1] < 0))
        )
        direction_err += int(np.count_nonzero(truth != got))
    return dict(
        windows=exact,
        address_sha256=address,
        source="qualified training quotes only",
        exact_f64_zip_level1=dict(
            version=zlib.ZLIB_RUNTIME_VERSION,
            price_only_bytes_min_med_p95_max=np.percentile(
                sizes, [0, 50, 95, 100]
            ).tolist(),
            payload_bytes=sum(sizes),
        ),
        f32_relative_log=dict(
            direction_total=total,
            flats=tie,
            direction_err=direction_err,
            turn_err=turn_err,
            bytes=8192,
        ),
        flags_bytes_per512=64,
    )


if __name__ == "__main__":
    with open(sys.argv[1], "x") as f:
        json.dump(test(), f, indent=2)
