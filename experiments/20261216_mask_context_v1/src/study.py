"""Arithmetic of hidden candles. Observed shapes and explicit byte counts, no neural model."""

import hashlib
import json
import struct
import subprocess
import sys
import zlib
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


def cluster(values, blocks):
    # Paired resampling of full market time blocks, common draws across methods.
    if len(values) == 0:
        return None
    labels, group = np.unique(blocks, return_inverse=True)
    count = np.bincount(group)
    total = np.bincount(group, weights=values.astype(float))
    index = np.random.default_rng(P["seed"]).integers(
        len(labels), size=(P["rounds"], len(labels))
    )
    means = total[index].sum(1) / count[index].sum(1)
    return [float(values.mean()), *np.quantile(means, [0.025, 0.975]).tolist()]


def codec(x):
    # Lossless in the validated integer units, including the price anchor.
    a = int(x[0, 0])
    delta = x - np.r_[a, x[:-1, 3]][:, None]
    q = max(1, int(np.gcd.reduce(np.abs(delta.ravel()))))
    code = delta // q
    n = next(
        j
        for j in (1, 2, 4, 8)
        if code.min() >= -(2 ** (8 * j - 1)) and code.max() < 2 ** (8 * j - 1)
    )
    c = code.T.astype("<i" + str(n))
    return struct.pack("<qqB", a, q, n) + zlib.compress(c.tobytes(), 6)


def restore(buf):
    a, q, n = struct.unpack("<qqB", buf[:17])
    d = (
        np.frombuffer(zlib.decompress(buf[17:]), dtype="<i" + str(n))
        .reshape(4, 512)
        .T.astype("i8")
        * q
    )
    return d + np.r_[a, a + d[:-1, 3].cumsum()][:, None]


def candle(x):
    o, h, low, c = x.transpose(2, 0, 1)
    u = h - np.maximum(o, c)
    v = np.minimum(o, c) - low
    if (np.minimum(u, v) < 0).any():
        raise ValueError("invalid quote")
    kind = np.select(
        [(u == 0) & (v == 0), v == 0, u == 0, u > v, v > u], [0, 1, 2, 3, 4], 5
    )
    return 6 * (np.sign(c - o) + 1) + kind


def histogram(y, k=18):
    out = np.zeros((len(y), k))
    np.add.at(out, (np.arange(len(y))[:, None], y), 1)
    return out


def visible(x):
    # 32 hidden bars plus a 16-bar quarantine on either side.
    far = np.r_[0:192, 320:512]
    near = np.r_[208:224, 288:304]
    a = x[:, far]
    size = (a[:, :, 1] - a[:, :, 2]) / a[:, :, 3]
    z = candle(a)
    # No artificial transition across the gap. Rows count empirical adjacent pairs.
    h = histogram(z)
    pairs = histogram((z[:, :-1] * 18 + z[:, 1:])[:, np.arange(383) != 191], 324)
    return h, histogram(candle(x[:, near])), size.mean(1), pairs.reshape(-1, 18, 18)


def collect(bars, parents, end, measure):
    count = []
    buff = []
    for start in range(0, len(parents), 256):
        addr = parents[start : start + 256]
        xx = prices(
            bars,
            np.array([i + end for _, _, i, _ in addr])[:, None] + np.arange(-512, 0),
        )
        if measure:
            for x in xx:
                buf = codec(x)
                if not np.array_equal(restore(buf), x):
                    raise ValueError("roundtrip")
                count.append(len(buf))
        buff.append((*visible(xx), candle(xx[:, 240:272])))
    return [np.concatenate(col) for col in zip(*buff)], count


def match(parents, size):
    # Candidates within product and time block; no hidden observations used.
    groups = defaultdict(list)
    for i, (pr, blk, _, _) in enumerate(parents):
        groups[pr, blk].append(i)
    left = []
    right = []
    for key in sorted(groups):
        ids = sorted(groups[key], key=lambda j: size[j])
        left += ids[0 : len(ids) - 1 : 2]
        right += ids[1::2]
    return np.array(left, dtype=int), np.array(right, dtype=int)


def loss(q, y):
    return -np.log2(q[np.arange(len(q))[:, None], y]).mean(1)


def audit(bars, train, parents, end):
    history, lengths = collect(bars, parents, end, end == 512)
    far, near, size, pair, y = history
    a, b = match(parents, size)
    result = {"parents": len(parents), "matches": len(a)}
    if lengths:
        result.update(
            cost={
                "p10_p50_p90": np.quantile(lengths, [0.1, 0.5, 0.9]).tolist(),
                "at_most_512": float(np.mean(np.array(lengths) <= 512)),
                "at_most_1536": float(np.mean(np.array(lengths) <= 1536)),
                "roundtrips": len(lengths),
            }
        )
    if not len(a):
        return result
    pr = np.array([p[0] for p in parents])
    blk = np.array([p[1] for p in parents])[a]
    prior = np.stack([train.get(product, train["*"]) for product in pr])
    short = (near + P["prior"] * prior) / (32 + P["prior"])
    wide = (far + P["prior"] * prior) / (384 + P["prior"])
    mix = 0.5 * (short + wide)
    swapped = mix.copy()
    swapped[a] = 0.5 * (short[a] + wide[b])
    swapped[b] = 0.5 * (short[b] + wide[a])

    def both(value):
        return (value[a] + value[b]) * 0.5

    scores = {
        k: both(loss(v, y))
        for k, v in [
            ("prior", prior),
            ("short", short),
            ("wide", wide),
            ("mixed", mix),
            ("swapped", swapped),
        ]
    }
    result.update(
        n_products=len(set(pr[a])),
        n_blocks=len(set(blk)),
        bits_per_bar={k: float(v.mean()) for k, v in scores.items()},
    )
    for control in ["prior", "short", "swapped"]:
        result["gain_" + control] = cluster(scores[control] - scores["mixed"], blk)
    # Additional chain score conditions on the preceding true hidden symbol. Never a blind read.
    chain = (pair + P["prior"] * mix[:, None, :]) / (
        pair.sum(2, keepdims=True) + P["prior"]
    )
    nll = -np.log2(chain[np.arange(len(y))[:, None], y[:, :-1], y[:, 1:]]).mean(1)
    result["within_span_only"] = cluster(both(loss(mix, y[:, 1:]) - nll), blk)
    n, k, m = P["minimum_support"]
    result["support"] = len(a) >= n and len(set(blk)) >= k and len(set(pr[a])) >= m
    result["context"] = bool(
        result["support"]
        and min(result["gain_short"][0], result["gain_prior"][0]) >= P["min_bit_gain"]
        and result["gain_swapped"][0] >= P["min_correct_advantage"]
        and min(result["gain_" + key][1] for key in ["short", "prior", "swapped"]) > 0
    )
    return result


def main(cache):
    info = identity(cache)
    info["zlib"] = zlib.ZLIB_RUNTIME_VERSION
    runs = json.loads((cache / "catalog.json").read_text())["runs"]
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    data = dict(identity=info, periods={})
    for p in P["periods"]:
        train = timeline(runs, bars, p, "train")[0]
        parents = timeline(runs, bars, p, "development")[0]
        counts = defaultdict(lambda: np.ones(18))
        for i in range(0, len(train), 256):
            addr = train[i : i + 256]
            x = prices(
                bars, np.array([j for _, _, j, _ in addr])[:, None] + np.arange(512)
            )
            for ct, row in zip(histogram(candle(x)), addr):
                counts[row[0]] += ct
                counts["*"] += ct
        bank = {k: v / v.sum() for k, v in counts.items()}
        results = {e: audit(bars, bank, parents, e) for e in P["ends"]}
        data["periods"][p] = results
        print(
            p, results[512].get("gain_short"), results[512].get("context"), flush=True
        )
    data["candidate"] = all(
        r.get("context", False) for r in data["periods"][1].values()
    )
    out = ROOT / "runs" / "screen"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "result.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
