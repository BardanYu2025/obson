"""Pure arithmetic on the training period only. No neural import or fitting."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(f):
    with f.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def load():
    spec = json.loads((ROOT / "configs/source.json").read_text())
    root = ROOT.parents[1] / spec["base"]
    for name, digest in spec["cache"].items():
        if sha(root / name) != digest:
            raise ValueError(name)
    meta = json.loads((root / "catalog.json").read_text())
    for k in ("inputs", "design"):
        if meta[k] != spec[k]:
            raise ValueError(k)
    bars = np.memmap(root / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)])
    # Disjoint 576-minute runs, earliest finishing first for overlapping contracts.
    pool = defaultdict(list)
    for product, code, period, part, i, n in meta["runs"]:
        if period != 1 or part != "train":
            continue
        if product in ("IF", "SA", "lh", "sn", "OI"):
            raise ValueError("held market")
        for t in range(i, i + n - 575, 576):
            lo, hi = int(bars["m"][t]), int(bars["m"][t + 575])
            if lo // 40320 == hi // 40320:
                pool[product].append((hi, lo, t))
    selected = []
    for product in sorted(pool):
        last = -1
        for end, start, t in sorted(pool[product]):
            if start > last:
                selected.append(t)
                last = end
    return bars, np.array(selected, dtype="<i8"), len(pool)


def as_half(x):
    z = np.ascontiguousarray(x, dtype="<f2")
    if not np.isfinite(z).all():
        raise ValueError("overflow")
    return np.frombuffer(z.tobytes(), dtype="<f2").reshape(x.shape).astype("f8")


def arithmetic():
    bars, ids, products = load()
    j = np.arange(512)
    q = np.cos(np.pi / 512 * (j[:, None] + 0.5) * np.arange(64)) / 16
    q[:, 0] /= np.sqrt(2)
    # No network. A constructive example of a 2048-byte code with analytic
    # access to all returns and leading time modes. Actual network must learn.
    out = defaultdict(int)
    energy = np.zeros(3)
    for start in range(0, len(ids), 128):
        x = bars["x"][ids[start : start + 128, None] + np.arange(576), :4]
        if (x <= 0).any() or not np.isfinite(x).all():
            raise ValueError("quote")
        o, h, l, c = x.transpose(2, 0, 1)
        r = 1e4 * np.log(c / np.column_stack([o[:, 0], c[:, :-1]]))
        g = 1e4 * np.log(o / np.column_stack([o[:, 0], c[:, :-1]]))
        u = 1e4 * np.log(h / np.maximum(o, c))
        b = 1e4 * np.log(np.minimum(o, c) / l)
        v = 1e4 * np.log(h / l)
        # A positive training-time scalar is immaterial to the subspace.
        raw = r[:, :512]
        fields = np.stack(
            [r, g, u, b, v, np.zeros_like(v), np.zeros_like(v), np.zeros_like(v)], -1
        )[:, :512]
        code = as_half(np.column_stack([raw, (q.T @ fields).reshape(len(r), -1)]))
        assert code.size * 2 == len(r) * 2048
        pred = q @ code[:, 512:].reshape(-1, 64, 8)
        y = np.sign(c[:, 31:256] - c[:, :225])

        def direction(z):
            level = z.cumsum(1)
            return np.sign(level[:, 31:256] - level[:, :225])

        def profile(z):
            s = np.pad(z.cumsum(1), ((0, 0), (1, 0)))
            d = s[:, 47:] - s[:, :-47]
            return np.sign((d[:, :81] - d[:, 129:210]).round(9))

        tr = profile(v[:, :512])
        for key, orig, guess in [
            ("raw", y, direction(code[:, :512])),
            ("smooth", y, direction(pred[..., 0])),
            ("range", tr, profile(pred[..., 4])),
            ("range_half", tr, profile(as_half(v[:, :512]))),
        ]:
            out[key + "_valid"] += int((orig != 0).sum())
            out[key + "_hits"] += int(((orig != 0) & (orig == guess)).sum())
        # Every strict interior peak depends only on signs. Use raw quote truth including ties.
        out["return_sign_errors"] += int(
            (np.sign(as_half(r[:, 1:])) != np.sign(c[:, 1:] - c[:, :-1])).sum()
        )
        out["return_signs"] += int(r[:, 1:].size)
        out["ties"] += int((np.diff(c, axis=1) == 0).sum())
        # Oracle estimate of upstream OHLC scarcity at constant rate.
        o0 = code[:, :512].cumsum(1) - code[:, :512] + pred[..., 1]
        close = code[:, :512].cumsum(1)
        model = np.stack(
            [
                o0,
                np.maximum(o0, close) + pred[..., 2],
                np.minimum(o0, close) - pred[..., 3],
                close,
            ],
            -1,
        )
        ref = 1e4 * np.log(x[:, :512] / o[:, 0, None, None])
        energy[0] += abs(ref - model).sum()
        energy[1] += abs(ref[..., 3] - close).sum()
        energy[2] += (pred[..., 2:] < 0)[..., :2].any(-1).sum()
    return {
        "windows": len(ids),
        "products": products,
        "address_sha": hashlib.sha256(ids.tobytes()).hexdigest(),
        "split": "train",
        "counts": dict(out),
        "mae_ohlc_log_bp": energy[0] / (len(ids) * 2048),
        "mae_close_log_bp": energy[1] / (len(ids) * 512),
        "negative_wicks": energy[2] / (len(ids) * 512),
    }


if __name__ == "__main__":
    for name, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        if sha(ROOT / name) != h:
            raise ValueError(name)
    dest = ROOT / "runs" / "arithmetic.json"
    dest.parent.mkdir(exist_ok=True)
    result = arithmetic()
    with dest.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result)
