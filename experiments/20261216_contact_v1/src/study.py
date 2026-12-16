"""Price-level contact study. No neural training or weights."""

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


def unit(u):
    return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-10)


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
    ), dif[:, 0]


def event(x):
    # OHLC oriented upwards, may use negative prices in the mirror.
    high, close = x[:, :, 1], x[:, :, 3]
    level = high[:, :32].max(1)
    hit = high[:, 32:56] > level[:, None]
    when = hit.argmax(1) + 32
    future = close[np.arange(len(x))[:, None], when[:, None] + np.arange(1, 9)]
    above = future > level[:, None]
    return hit.any(1), when, level, above


def panel(bars, parents, mirror):
    rows = [(pr, blk, i + t) for pr, blk, i, _ in parents for t in P["endpoints"]]
    if not rows:
        return None
    pr, blk, end = map(np.asarray, zip(*rows))
    x = prices(bars, end[:, None] + np.arange(-64, 0))
    if mirror:
        x = -x[:, :, [0, 2, 1, 3]]
    valid, when, ref, above = event(x)
    n = above.sum(1)
    sign = (n >= 6).astype(int) - (n <= 2).astype(int)
    low = x[:, :, 2].min(1)
    span = x[:, :, 1].max(1) - low
    ok = valid & (sign != 0) & (span > 0)
    x = x[ok]
    last = (x[:, -1, 3] - ref[ok]) / span[ok]
    before = (x[:, 31, 3] - ref[ok]) / span[ok]
    return dict(
        pr=pr[ok],
        blk=blk[ok],
        end=end[ok],
        x=x,
        level=ref[ok],
        t=when[ok],
        y=sign[ok],
        last=last,
        before=before,
        tight=((n <= 1) | (n >= 7))[ok],
        count=n[ok],
        eligible=int(valid.sum()),
        total=len(rows),
        mirror=mirror,
    )


def match(s, tight=False):
    groups = defaultdict(list)
    for i, vals in enumerate(zip(s["pr"], s["blk"], np.sign(s["last"]))):
        if tight and not s["tight"][i]:
            continue
        groups[vals].append(i)
    pairs = []
    for key in sorted(groups):
        row = groups[key]
        neg = [j for j in row if s["y"][j] < 0]
        for i in row:
            if not neg:
                break
            if s["y"][i] != 1:
                continue
            a = np.abs(s["last"][neg] - s["last"][i])
            b = np.abs(s["before"][neg] - s["before"][i])
            cost = np.maximum(a / 0.10, b / 0.20)
            j = int(cost.argmin())
            if cost[j] <= 1:
                pairs.append([i, neg.pop(j)])
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def shift(x):
    z = x.astype(float)
    return unit((z - z.mean((1, 2), keepdims=True)).reshape(len(x), -1))


def relations(x):
    # Query-agnostic dictionary. Neither the first 32-bar boundary nor its trigger is requested.
    c = x[:, :, 3]
    out = []
    contacts = []
    for j in (8, 16, 24, 40, 48):
        for direction, field in ((1, 1), (-1, 2)):
            h = direction * x[:, :, field]
            ref = h[:, :j].max(1)
            out.append(np.sign(direction * c - ref[:, None]))
            hit = h[:, j:56] > ref[:, None]
            t = j + hit.argmax(1)
            after = (
                direction * c[np.arange(len(c))[:, None], t[:, None] + np.arange(-3, 9)]
            )
            contacts.append(np.sign(after - ref[:, None]) * hit.any(1)[:, None])
    return unit(np.concatenate(out, axis=1)), unit(np.concatenate(contacts, axis=1))


def aligned(x):
    ok, t, level, _ = event(x)
    # Only this privileged reader has the exact event definition. No count passed.
    idx = t[:, None] + np.arange(-3, 9)
    z = x[np.arange(len(x))[:, None], idx, 3] - level[:, None]
    return unit(np.sign(z) * ok[:, None]), np.where(ok, t, -1)


def compressed(bars, s):
    # 2/2/4 bits across high,low,close. Also evaluate a side-specific 4+4 upper bound.
    hi = []
    both = []
    thin = []
    for i in range(0, len(s["y"]), 512):
        x = prices(bars, s["end"][i : i + 512, None] + np.arange(-512, 0))
        if s["mirror"]:
            x = -x[:, :, [0, 2, 1, 3]]
        floor = x[:, :, 2].min(1)
        span = np.maximum(x[:, :, 1].max(1) - floor, 1)

        def scale(field, n):
            return (
                (x[:, -64:, field] - floor[:, None]) * n + span[:, None] // 2
            ) // span[:, None]

        thin.append(np.repeat(scale(3, 255)[:, :, None], 4, 2))
        close = scale(3, 15)
        hi.append(np.stack([close, scale(1, 15), close, close], 2))
        both.append(np.stack([close, 5 * scale(1, 3), 5 * scale(2, 3), close], 2))
    return np.concatenate(hi), np.concatenate(both), np.concatenate(thin)


def representations(bars, s):
    x = s["x"]
    side, both, thin = compressed(bars, s)
    same = s["t"]
    features = {"chart": shift(x), "means": shift(x.reshape(len(x), 8, 8, 4).mean(2))}
    features["level_bank"], features["contact_bank"] = relations(x)
    features["close_levels"], features["close_contacts"] = relations(thin)
    features["byte_chart"] = shift(both)
    features["byte_levels"], features["byte_contacts"] = relations(both)
    result = {k: (v, None) for k, v in features.items()}
    for key, view in [
        ("aligned_quotes", x),
        ("aligned_byte", both),
        ("aligned_side", side),
        ("aligned_close", thin),
    ]:
        a, t = aligned(view)
        result[key] = (a, t == same)
    return result


def summary(s, pairs):
    idx = pairs[:, 0]
    return dict(
        total=s["total"],
        eligible=s["eligible"],
        pos=int((s["y"] == 1).sum()),
        neg=int((s["y"] == -1).sum()),
        match=len(pairs),
        blocks=len(set(s["blk"][idx])),
        products=len(set(s["pr"][idx])),
        paired_address_hash=hashlib.sha256(
            s["end"][pairs].astype("<i8").tobytes()
        ).hexdigest(),
    )


def review(bars, cal, s):
    pairs = match(s)
    strict = match(s, True)
    out = summary(s, pairs)
    out["strict_pairs"] = len(strict)
    ask = prompts(cal, s, pairs) if cal and len(pairs) else None
    if not ask:
        return out
    hard = prompts(cal, s, strict) if len(strict) else None
    bank = representations(bars, cal)
    results = {}
    diff = {}
    for key, (x, located) in representations(bars, s).items():
        ok = np.zeros(len(x), bool) if located is None else located
        score, points = ranking(s, pairs, ask, bank[key][0], x, ok)
        diff[key] = points
        if located is None:
            del score["clean_with_times"], score["noise_with_times"]
        else:
            score["paired_times"] = cluster(
                located[pairs].all(1), s["blk"][pairs[:, 0]]
            )
        if hard:
            score["strict"] = ranking(s, strict, hard, bank[key][0], x, ok)[0]["clean"]
        results[key] = score
    out["measures"] = results
    oracle = "aligned_quotes"
    blind = [key for key in results if not key.startswith("aligned_")]
    best = max(blind, key=lambda key: results[key]["clean"][0])
    diffs = {
        key: cluster(diff[oracle] - diff[key], s["blk"][pairs[:, 0]]) for key in blind
    }
    out["paired_gain"] = diffs
    g = P["gate"]
    strong = results[oracle]
    out["gate"] = dict(
        support=len(pairs) >= g["min_pairs"]
        and out["blocks"] >= g["min_blocks"]
        and out["products"] >= g["min_products"],
        headroom=max(results[f]["clean"][2] for f in blind) < g["blind_cap"],
        mechanism=diffs[best][0] >= g["min_gain"]
        and min(v[1] for v in diffs.values()) > 0,
        stability=abs(strong["noise"][0] - strong["clean"][0]) <= g["noise_loss"],
        byte_unsolved=max(
            results[f]["clean"][0]
            for f in ("aligned_side", "aligned_byte", "aligned_close")
        )
        < g["blind_cap"],
        robust=bool(hard)
        and strong["strict"][0] > max(results[f]["strict"][0] for f in blind),
    )
    return out


def main(cache):
    info = identity(cache)
    runs = json.loads((cache / "catalog.json").read_text())["runs"]
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    data = dict(identity=info, periods={})
    for p in P["periods"]:
        study = {}
        parents = timeline(runs, bars, p, "development")[0]
        support = timeline(runs, bars, p, "calibration")[0]
        for name, mirror in [("high", False), ("low", True)]:
            s = panel(bars, parents, mirror)
            if not s:
                continue
            if p == 1:
                cal = panel(bars, support, mirror)
                r = review(bars, cal, s)
                r["examples"] = summary(cal, match(cal))
            else:
                r = summary(s, match(s))
            study[name] = r
            print(p, name, r["match"], r.get("gate"), flush=True)
        data["periods"][p] = study
    arms = data["periods"][1]
    data["pilot_eligible"] = all(
        k in arms and "gate" in arms[k] and all(arms[k]["gate"].values())
        for k in ["high", "low"]
    )
    out = ROOT / "runs" / "screen"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "result.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
