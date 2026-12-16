"""Read-only quote arithmetic. Never load checkpoints or follow another experiment's code."""

import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .state import Ring, decode, direct, raw_target, snapshot, witness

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


def stream_test(bars, parents):
    _, _, start, phase = parents[0]
    x = prices(bars, np.arange(start, start + 1023))
    stream = Ring(phase)
    for t, bar in enumerate(x, 1):
        z = stream.append(bar)
        if z.nbytes != 512 or not np.array_equal(
            z, snapshot(x[None, max(0, t - 512) : t], (phase + t) % 4)[0]
        ):
            raise ValueError("rolling mismatch")
    return dict(compared=len(x), mismatches=0)


def samples(bars, parents):
    addr = [
        (pr, blk, i + t, (k + t) % 4)
        for pr, blk, i, k in parents
        for t in P["endpoints"]
    ]
    if not addr:
        return None
    pr, blk, end, phase = map(np.asarray, zip(*addr))
    raw = prices(bars, end[:, None] + np.arange(-64, 0))
    sign, time, clear, robust = raw_target(raw)
    x = raw[clear]
    c = x[:, :, 3]
    r = (x[:, :, 1].max(1) - x[:, :, 2].min(1))[:, None]
    shape = ((c - c.mean(1, keepdims=True)) / r).reshape(len(x), 8, 8).mean(2)
    return dict(
        pr=pr[clear],
        blk=blk[clear],
        end=end[clear],
        phase=phase[clear],
        y=sign[clear],
        time=time[clear],
        robust=robust[clear],
        shape=shape,
    )


def matched(s, strict=False):
    used = defaultdict(list)
    for j, (pr, block) in enumerate(zip(s["pr"], s["blk"])):
        if strict and not s["robust"][j]:
            continue
        used[pr, block].append(j)
    pairs = []
    for key in sorted(used):
        pool = used[key]
        neg = [j for j in pool if s["y"][j] < 0]
        for i in pool:
            if not neg:
                break
            if s["y"][i] < 0:
                continue
            distance = np.sqrt(np.mean((s["shape"][neg] - s["shape"][i]) ** 2, axis=1))
            j = distance.argmin()
            if distance[j] <= P["gate"]["max_shape_rmse"]:
                pairs.append((i, neg.pop(j)))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def unit(u):
    return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-10)


def features(h, low_series):
    # Read only the requested window. Fill for similarity only, never for timing credit.
    def nearest(x, valid):
        pos = np.broadcast_to(np.arange(64), x.shape)
        prev = np.maximum.accumulate(np.where(valid, pos, -100), axis=1)
        nxt = np.minimum.accumulate(np.where(valid, pos, 164)[:, ::-1], axis=1)[:, ::-1]
        use = np.where(pos - prev <= nxt - pos, prev, nxt)
        return np.where(
            valid.any(1, keepdims=True),
            np.take_along_axis(x, use.clip(0, 63), axis=1),
            0,
        ).astype("f8")

    hi = nearest(h, h >= 0)
    lo = nearest(low_series, low_series < (1 << 60))
    path = np.stack([hi, lo], 2)
    z = path - path.mean((1, 2), keepdims=True)
    tiles = z.reshape(len(z), 8, 8, 2).mean(2).reshape(len(z), 16)
    curve = []
    for x in (hi, -lo):
        a = np.maximum.accumulate(x, axis=1)[:, :-1]
        b = np.maximum.accumulate(x[:, ::-1], axis=1)[:, ::-1][:, 1:]
        curve.append(a - b)
    return dict(
        profile=unit(z.reshape(len(z), 128)),
        tiles=unit(tiles),
        split=unit(np.concatenate(curve, axis=1)),
    )


def predict(bars, s, mode, lag, blind):
    n = len(s["y"])
    h = np.empty((n, 64), "i8")
    low_series = np.empty_like(h)
    for p in range(4):
        where = np.flatnonzero((s["phase"] + lag) % 4 == p)
        for k in range(0, len(where), 256):
            idx = where[k : k + 256]
            x = prices(bars, (s["end"][idx] + lag)[:, None] + np.arange(-512, 0))
            if mode in ("anchored", "repacked"):
                aligned = mode == "anchored"
                z = snapshot(x, p, aligned)
                h[idx], low_series[idx] = decode(z, p, lag, aligned=aligned)
            else:
                h[idx], low_series[idx] = direct(x, lag, mode)
    y, pos, _ = witness(h, low_series)
    return y, pos, features(h, low_series) if blind else None


def summarize(s):
    if s is None:
        return {}
    pairs = matched(s)
    return dict(
        pair_blocks=len(set(s["blk"][pairs[:, 0]])),
        pair_products=len(set(s["pr"][pairs[:, 0]])),
        positive=int((s["y"] > 0).sum()),
        negative=int((s["y"] < 0).sum()),
        blocks=len(set(s["blk"])),
        products=len(set(s["pr"])),
        strict=int(s["robust"].sum()),
        pairs=len(matched(s)),
        strict_pairs=len(matched(s, True)),
        addresses_sha256=hashlib.sha256(s["end"].astype("<i8").tobytes()).hexdigest(),
    )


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


def prompts(cal, s, pairs):
    rng = np.random.default_rng(P["seed"])
    rows = []
    for product in sorted(set(s["pr"][pairs[:, 0]])):
        group = np.flatnonzero(s["pr"][pairs[:, 0]] == product)
        pool = [
            np.flatnonzero((cal["pr"] != product) & (cal["y"] == y)) for y in (1, -1)
        ]
        if min(map(len, pool)) < P["per_class"]:
            return None
        ids = np.stack(
            [
                [rng.choice(v, P["per_class"], replace=False) for v in pool]
                for _ in range(P["prompts"])
            ]
        )
        rows.append((group, ids))
    return rows


def ranking(s, pairs, prompt, bank, test, valid):
    # Query label codes only the role of support examples. No event positions used by the scorer.
    q = pairs.reshape(-1)
    dif = np.zeros((len(pairs), 2))
    weight = np.ones((2, 2, P["per_class"]))
    weight[:, 1, :] = -1
    weight[1, :, : P["flip_per_class"]] *= -1
    for group, ids in prompt:
        unique, inverse = np.unique(ids, return_inverse=True)
        sim = test[pairs[group].ravel()] @ bank[unique].T
        sim = (sim + sim**2) * 0.5
        sim = sim[:, inverse.reshape(-1)].reshape(len(group), 2, *ids.shape)
        margin = sim[:, 0] - sim[:, 1]
        ranks = np.einsum("ntij,kij->ntk", margin, weight)
        dif[group] = ((ranks > 1e-10) + 0.5 * (np.abs(ranks) <= 1e-10)).mean(1)
    ok = valid[q].reshape(-1, 2).all(1)
    blk = s["blk"][pairs[:, 0]]
    return dict(
        clean=cluster(dif[:, 0], blk),
        noise=cluster(dif[:, 1], blk),
        clean_with_times=cluster(dif[:, 0] * ok, blk),
        noise_with_times=cluster(dif[:, 1] * ok, blk),
    )


def assess(bars, s, cal, blind):
    pairs = matched(s)
    strict = matched(s, True)
    ask = prompts(cal, s, pairs) if blind and cal is not None and len(pairs) else None
    hard = prompts(cal, s, strict) if ask is not None and len(strict) else None
    result = {}
    for mode in P["methods"]:
        rows = []
        for lag in P["lags"]:
            y, t, f = predict(bars, s, mode, lag, ask is not None)
            rows.append((y, t, f))
        ys = np.stack([r[0] for r in rows])
        ts = np.stack([r[1] for r in rows])
        err = np.max(np.abs(ts - s["time"]), axis=2)
        correct = ys == s["y"]
        exact = err == 0
        joint = correct & exact

        def by_label(mask):
            return [
                float(mask[s["y"] == label].mean()) if (s["y"] == label).any() else None
                for label in (1, -1)
            ]

        out = dict(
            by_lag=[
                dict(sign=by_label(a), joint=by_label(b), within_one=by_label(c))
                for a, b, c in zip(correct, joint, correct & (err <= 1))
            ],
            same_three_times=cluster(exact.all(0), s["blk"]),
            all_correct=cluster(joint.all(0), s["blk"]),
            per_class=by_label(joint.all(0)),
        )
        if len(pairs):
            blocks = s["blk"][pairs[:, 0]]
            out["paired_all_times"] = cluster(exact.all(0)[pairs].all(1), blocks)
            out["paired_known_rule"] = cluster(joint.all(0)[pairs].all(1), blocks)
        if ask is not None:
            bank = predict(bars, cal, mode, 0, True)[2]
            out["blind"] = {}
            for feat in P["examples"]:
                first = ranking(
                    s, pairs, ask, bank[feat], rows[0][2][feat], exact.all(0)
                )
                late = ranking(
                    s, pairs, ask, bank[feat], rows[-1][2][feat], exact.all(0)
                )
                robust = (
                    ranking(s, strict, hard, bank[feat], rows[0][2][feat], exact.all(0))
                    if hard
                    else None
                )
                out["blind"][feat] = dict(first=first, late=late, strict=robust)
        result[mode] = out
    return result


def qualification(stats, result):
    g = P["gate"]
    support = (
        min(stats["positive"], stats["negative"]) >= g["n_each"]
        and stats["pair_blocks"] >= g["time_blocks"]
        and stats["pair_products"] >= g["products"]
        and stats["pairs"] >= g["pairs"]
    )
    reads = [f["first"] for v in result.values() for f in v.get("blind", {}).values()]
    if not reads:
        return dict(support=support, eligible=False)
    best = max(f["clean"][0] for f in reads)
    top = max(f["clean"][2] for f in reads)
    noisy = max(f["noise"][0] for f in reads)
    stable = (
        abs(best - max(reads, key=lambda f: f["clean"][0])["noise"][0])
        <= 1 - P["min_stability"]
    )
    where = max(v["paired_all_times"][0] for v in result.values())
    known = max(v["paired_known_rule"][0] for v in result.values())
    return dict(
        support=support,
        best_blind=best,
        max_upper=top,
        best_noisy=noisy,
        paired_location=where,
        paired_known=known,
        stable=stable,
        eligible=bool(
            support
            and top < g["near_ceiling"]
            and known - best >= g["required_gap"]
            and stable
            and abs(best - noisy) <= 1 - P["min_stability"]
        ),
    )


def main(cache):
    info = identity(cache)
    runs = json.loads((cache / "catalog.json").read_text())["runs"]
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    data = dict(identity=info, periods={})
    for p in P["periods"]:
        study = {}
        for part in ["train", "calibration", "development"]:
            addr, stats = timeline(runs, bars, p, part)
            if part == "train":
                stats["stream"] = stream_test(bars, addr)
            else:
                obj = samples(bars, addr)
                stats.update(summarize(obj))
                if part == "calibration":
                    cal = obj
                if part == "development" and obj is not None and len(obj["y"]):
                    study["methods"] = assess(bars, obj, cal, p == P["primary"])
                    if p == P["primary"]:
                        study["gate"] = qualification(stats, study["methods"])
            study[part] = stats
        data["periods"][p] = study
        print(p, stats, study.get("gate"), flush=True)
    out = ROOT / "runs" / "screen"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "result.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
