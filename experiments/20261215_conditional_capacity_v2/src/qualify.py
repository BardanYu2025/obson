"""Market arithmetic only. No network import or fit."""

from pathlib import Path
import numpy as np
from . import operator
import json
import hashlib
import argparse

ROOT = Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "configs/reference.json").read_text())
ADDR = ((403, 512), (163, 272))
PAIRS = ((0, 1), (2, 3))


def check(f, h):
    with f.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != h:
            raise ValueError(str(f))


def addresses(catalog, bars, per, part):
    if part not in ("train", "development"):
        raise ValueError()
    days = 84 if per == 15 else 28
    rows = []
    for prod, contract, p, split, start, n in catalog:
        if split != part or p != per:
            continue
        if prod in {"lh", "IF", "sn", "SA", "OI"}:
            raise ValueError("Wrong split")
        for i in range(start, start + n - 511, 512):
            a, b = int(bars[i]["m"]), int(bars[i + 511]["m"])
            if a // (1440 * days) == b // (1440 * days):
                rows.append((a, b, prod, i))
    selected = []
    last = {}
    for a, b, prod, i in sorted(rows):
        if a <= last.get(prod, -1):
            continue
        last[prod] = b
        selected.append((prod, a // (1440 * days), i, a, b))
    if part == "train":
        ids = np.linspace(0, len(selected) - 1, min(len(selected), 2048), dtype=int)
        selected = [selected[k] for k in ids]
    return selected


def channels(x):
    o, h, low, c = x.transpose(2, 0, 1)
    return np.stack(
        [
            h - np.maximum(o, c),
            np.maximum(o - c, 0),
            np.minimum(o, c) - low,
            np.maximum(c - o, 0),
        ],
        axis=2,
    ).clip(min=0)


def terms(x, lag):
    # Row j receives contributions only from i in [j-lag,j).
    a = channels(x)
    s = np.pad(np.cumsum(a, axis=1), ((0, 0), (1, 0), (0, 0)))
    i = np.arange(x.shape[1])
    prev = s[:, i] - s[:, np.maximum(i - lag, 0)]
    return np.stack(
        [prev[:, :, i] * a[:, :, j] - prev[:, :, j] * a[:, :, i] for i, j in PAIRS], 2
    )


def price_excursion(x, lag):
    high = x[:, :, 1]
    low = x[:, :, 2]
    down = np.zeros_like(high)
    up = down.copy()
    for i in range(1, lag + 1):
        np.maximum(down[:, i:], high[:, :-i] - low[:, i:], out=down[:, i:])
        np.maximum(up[:, i:], high[:, i:] - low[:, :-i], out=up[:, i:])
    return np.stack([down, up], 2)


def classify(a):
    return np.where(abs(a) > 1.0e-7, np.sign(a), 0).astype("i1")


def truth(x, s, e):
    z = x[:, s:e, :]
    return classify(terms(z, 7).sum(1)), price_excursion(z, 13).max(1)


def quad(x):
    # 128 four-bar candles in common log bp, one byte per field.
    r = x.reshape(len(x), 128, 4, 4)
    v = np.stack(
        [r[:, :, 0, 0], r[:, :, :, 1].max(2), r[:, :, :, 2].min(2), r[:, :, -1, 3]], 2
    )
    return np.rint(np.arcsinh(v / 15) * 20).clip(-127, 127).astype("i1")


def thin(x):
    # A signed body (3 bits) and two wicks (2 bits each), plus two scale bytes per 16.
    o, h, low, c = x.reshape(len(x), 32, 16, 4).transpose(3, 0, 1, 2)
    b = c - o
    u = h - np.maximum(o, c)
    d = np.minimum(o, c) - low
    level = np.concatenate([np.abs(b), u, d], axis=2).mean(2)
    logscale = (
        np.rint(128 + 16 * np.log(np.maximum(level, 1e-5))).clip(0, 255).astype("u1")
    )
    scale = np.exp((logscale.astype("f8") - 128) / 16)[:, :, None]

    def quantize(a):
        return np.rint(np.log1p(abs(a) / scale) / np.log(2)).clip(0, 3)

    words = (
        (np.sign(b) * quantize(b) + 3) * 16 + quantize(u) * 4 + quantize(d)
    ).astype("u1")
    bits = np.unpackbits(words[..., None], axis=3)[:, :, :, 1:].reshape(len(x), 32, 112)
    body = np.packbits(bits, axis=2)
    end = np.rint(np.arcsinh(c[:, :, -1] / 15) * 20 + 128).clip(0, 255).astype("u1")
    return np.concatenate([body, logscale[:, :, None], end[:, :, None]], 2)


def unthin(data):
    code = np.unpackbits(data[:, :, :14], axis=2).reshape(len(data), 32, 16, 7)
    v = np.packbits(np.pad(code, ((0, 0), (0, 0), (0, 0), (1, 0))), axis=3)[
        :, :, :, 0
    ].astype("f8")
    scale = np.exp((data[:, :, 14:15].astype("f8") - 128) / 16)

    def undo(x):
        return np.sign(x) * np.expm1(abs(x) * np.log(2)) * scale

    b, u, d = undo(v // 16 - 3), undo((v % 16) // 4), undo(v % 4)
    end = 15 * np.sinh((data[:, :, 15].astype("f8") - 128) / 20)
    start = np.pad(end[:, :-1], ((0, 0), (1, 0)))
    path = b.cumsum(2)
    c = (
        start[:, :, None]
        + path
        + (end - start - path[:, :, -1])[:, :, None] * np.arange(1, 17) / 16
    )
    o = c - b
    return np.stack([o, np.maximum(o, c) + u, np.minimum(o, c) - d, c], 3).reshape(
        len(v), 512, 4
    )


def moments(x):
    # 32 blocks of eight half-precision numbers. No test lag is stored.
    def reduce(t, op):
        return op(t.reshape(len(x), 32, 16, 2), axis=2)

    v = np.concatenate(
        [reduce(terms(x, k), np.sum) for k in (3, 11)]
        + [reduce(price_excursion(x, k), np.max) for k in (5, 21)],
        axis=2,
    )
    return np.arcsinh(v).astype("<f2")


def read_moments(data, s, e):
    # Weight additive quantities by overlapping length. Maxima use covered segment centers.
    v = np.sinh(data.astype("f8"))
    end = np.arange(16, 513, 16)
    wt = np.maximum(0, np.minimum(end, e) - np.maximum(end - 16, s)) / 16
    valid = (end - 8 >= s) & (end - 8 < e)
    summed = (v[:, :, :2] + v[:, :, 2:4]) * 0.5
    extreme = (v[:, :, 4:6] + v[:, :, 6:8]) * 0.5
    return classify((summed * wt[None, :, None]).sum(1)), extreme[:, valid].max(1)


def encode(x):
    codes = {
        "bar": thin(x),
        "four": quad(x),
        "interval": moments(x),
        "basis": operator.interval(x),
    }
    for code in codes.values():
        if code.nbytes != 512 * len(x) or not np.isfinite(code).all():
            raise AssertionError("State storage")
    return codes


def readback(codes, s, e):
    bars = unthin(codes["bar"])
    v = 15 * np.sinh(codes["four"].astype("f8") / 20)
    # Center in queried interval. Exclude pairs at the same four-bar address.
    ids = np.arange(2, 512, 4)
    part = v[:, (ids >= s) & (ids < e)]
    z, amp = operator.read(codes["basis"], s, e, 7, 13)
    return dict(
        basis=(classify(z), amp),
        bar=truth(bars, s, e),
        four=(classify(terms(part, 2).sum(1)), price_excursion(part, 3).max(1)),
        interval=read_moments(codes["interval"], s, e),
    )


def batches(rows, bars):
    report = [{} for _ in ADDR]
    for i in range(0, len(rows), 256):
        x = np.stack(
            [bars[idx : idx + 512]["x"][:, :4] for _, _, idx, _, _ in rows[i : i + 256]]
        )
        x = np.log(x / x[:, :1, :1]) * 10000
        codes = encode(x)
        for out, (s, e) in zip(report, ADDR):
            for k, (label, amp) in dict(
                raw=truth(x, s, e), **readback(codes, s, e)
            ).items():
                out.setdefault(k, []).append(np.column_stack([label, amp]))
    return [{k: np.concatenate(v) for k, v in out.items()} for out in report]


def pairs(bank, queries, bt, qt):
    # Mode 0 = same ranking, 1 = opposite ranking. No ID, direction or outcome supplied to the reader.
    rnd = np.random.default_rng(1512)
    bs = np.array([r[0] for r in bank])
    bins = {
        (i, j): np.flatnonzero((bt[:, 0] == i) & (bt[:, 1] == j))
        for i in [-1, 1]
        for j in [-1, 1]
    }
    if max(t[-1] for t in bank) >= min(t[-2] for t in queries):
        raise ValueError("Nonhistorical bank")
    out = []
    for qi, (a, b) in enumerate(qt[:, :2]):
        if not a or not b:
            continue
        sym = queries[qi][0]
        for mode in (0, 1):
            j = b if not mode else -b
            pos, neg = bins[(a, j)], bins[(-a, -j)]
            pos = pos[bs[pos] != sym]
            if len(pos) == 0:
                continue
            p = int(rnd.choice(pos))
            neg = neg[(bs[neg] != sym) & (bs[neg] != bs[p])]
            if len(neg) == 0:
                continue
            n = int(rnd.choice(neg))
            swap = int(rnd.integers(2))
            out.append(
                (
                    qi,
                    n if swap else p,
                    p if swap else n,
                    1 - 2 * swap,
                    (1 - 2 * swap) * (1 - 2 * mode),
                )
            )
    return np.asarray(out, dtype="i8").reshape(-1, 5)


def correctness(q, b, pairs):
    # predicted sign agreement, strict win = 1, ties carry one half
    i, j, k = pairs[:, :3].T
    d = q[i, :2] * (b[j, :2] - b[k, :2]) * pairs[:, 3:]
    return 0.5 + 0.5 * np.sign(d)


def mean_by_block(values, ix, n):
    return np.bincount(ix, weights=values, minlength=n)


def score(bank, queries, b, q):
    items = pairs(bank, queries, b["raw"], q["raw"])
    i = items[:, 0]
    groups, ix = np.unique([t[1] for t in queries], return_inverse=True)
    n = len(groups)
    weights = np.random.default_rng(1516).multinomial(n, [1 / n] * n, size=3000)
    denom = weights @ np.bincount(ix)
    denomp = weights @ np.bincount(ix[i], minlength=n)
    count = [
        int(np.sum((q["raw"][:, 0] == u) & (q["raw"][:, 1] == v)))
        for u in (-1, 1)
        for v in (-1, 1)
    ]
    result = dict(
        windows=len(q["raw"]),
        query_count=int(len(np.unique(i))),
        products=len({queries[j][0] for j in i}),
        items=len(items),
        blocks=len(np.unique(ix[i])),
        classes=count,
        methods={},
        pair_digest=hashlib.sha256(items.astype("<i8").tobytes()).hexdigest(),
    )
    valid = denomp > 0
    for key in q:
        v = correctness(q[key], b[key], items)
        err = abs(q[key][:, 2:] - q["raw"][:, 2:])
        pp = (weights @ mean_by_block(v.mean(1), ix[i], n))[valid] / denomp[valid]
        mae = (weights @ mean_by_block(err.mean(1), ix, n)) / denom
        result["methods"][key] = dict(
            retrieval=float(v.mean()),
            both_strict=float((v == 1).all(1).mean()),
            same=float(v[items[:, 3] == items[:, 4]].mean()),
            flip=float(v[items[:, 3] != items[:, 4]].mean()),
            sides=v.mean(0).tolist(),
            mae=float(err.mean()),
            mae_sides=err.mean(0).tolist(),
            amplitude_p90=float(np.quantile(err, 0.90)),
            block95_order=np.quantile(pp, [0.025, 0.975]).tolist(),
            block95_amplitude=np.quantile(mae, [0.025, 0.975]).tolist(),
        )
    keep = [v for k, v in result["methods"].items() if k != "raw"]
    result["supported"] = bool(
        min(count) >= 100
        and result["blocks"] >= 20
        and result["query_count"] >= 2000
        and len(pp) >= 2850
    )
    result["room"] = bool(
        result["supported"]
        and max(v["block95_order"][1] for v in keep) < 0.95
        and min(v["block95_amplitude"][0] for v in keep) > 1.0
    )
    return result


def archive_check(directory):
    rows = {}
    for f, h in REF["panels"].items():
        check(directory / f, h)
        with np.load(directory / f, allow_pickle=False) as ar:

            def load(k):
                x = ar[k]
                return np.log(x / x[:, :1, :1]) * 1e4

            x = load("truth")
            gold, targets = truth(x, *ADDR[0])
            methods = readback(encode(x), *ADDR[0])
            for k in ["free", "old", "price", "dct"]:
                methods[k] = truth(load(k), *ADDR[0])
            out = dict()
            for name, (v, u) in methods.items():
                keep = gold != 0
                out[name] = dict(
                    sign_exact=float((v[keep] == gold[keep]).mean()),
                    mae=float(abs(targets - u).mean()),
                )
            rows[f] = dict(windows=len(x), methods=out)
    return rows


def run(cache, archive):
    for name, h in REF["cache"].items():
        check(cache / name, h)
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    catalog = json.loads((cache / "catalog.json").read_text())["runs"]
    out = {"panels": archive_check(archive), "periods": {}}
    for per in [1, 5, 15]:
        bank = addresses(catalog, bars, per, "train")
        queries = addresses(catalog, bars, per, "development")
        b, q = batches(bank, bars), batches(queries, bars)
        result = [score(bank, queries, x, y) for x, y in zip(b, q)]
        out["periods"][str(per)] = dict(
            bank=len(bank),
            bank_sha=hashlib.sha256(json.dumps(bank).encode()).hexdigest(),
            query_sha=hashlib.sha256(json.dumps(queries).encode()).hexdigest(),
            recent=result[0],
            middle=result[1],
        )
        print(
            per,
            len(bank),
            len(queries),
            result[0]["query_count"],
            result[0]["room"],
            flush=True,
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("cache", "archive", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    if np.__version__ != "2.3.3":
        raise ValueError("Require numpy==2.3.3")
    sealed = json.loads((ROOT / "release.json").read_text())
    for name, h in sealed["files"].items():
        check(ROOT / name, h)
    results = run(a.cache, a.archive)
    with a.out.open("x") as f:
        json.dump(results, f, ensure_ascii=False, allow_nan=False, indent=2)
