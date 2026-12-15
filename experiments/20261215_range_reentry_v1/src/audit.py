"""Post hoc development arithmetic. Reads arrays only."""

import csv
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("42", "43")


def sha(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def tickmap(path):
    ticks = {}
    with path.open(encoding="utf-8-sig") as handle:
        for d in csv.DictReader(handle):
            if (
                d["ins_class"] != "FUTURE"
                or not d["delivery_month"]
                or not d["delivery_year"]
            ):
                continue
            y, m = int(float(d["delivery_year"])), int(float(d["delivery_month"]))
            key = f"{d['exchange_id']}.{d['product_id']}{y:04}{m:02}"
            ticks.setdefault(key, set()).add(float(d["price_tick"]))
    return {k: next(iter(v)) for k, v in ticks.items() if len(v) == 1}


def code(x):
    """Ordinal of distinct closing prices within a window. No side channel for ties."""

    def one(row):
        u, ids = np.unique(row, return_inverse=True)
        return np.rint(ids * min(1, 255 / max(1, len(u) - 1))).astype("u1")

    return np.stack([one(r) for r in x])


def facts(a, b):
    """Outside classes +1, +2, -1, -2; ties are not crossings."""
    label = np.zeros(len(a), dtype=int)
    for side in (1, -1):
        ref = (side * a).max(1, keepdims=True)
        y = side * b
        passes = y > ref
        returned = (np.maximum.accumulate(passes, axis=1) & (y < ref)).any(1)
        label += side * passes[:, -1].astype(int) * (1 + returned)
    return label


def split(x, n):
    p = x.astype("f8").reshape(-1, 2 * n)
    return p[:, :n], p[:, n:]


def card(y, p):
    tab = np.zeros((5, 5), int)
    np.add.at(tab, (y + 2, p + 2), 1)
    den = tab.sum(1)
    rec = [float(n / d) if d else None for n, d in zip(tab.diagonal(), den)]

    def mean(idx):
        return (
            float(np.mean([rec[i] for i in idx]))
            if all(den[i] > 0 for i in idx)
            else None
        )

    return dict(
        confusion=tab.tolist(),
        macro=mean(range(5)),
        out_macro=mean([0, 1, 3, 4]),
        recall=rec,
    )


def change(x):
    arr = [x[:, k - 160 : k] for k in range(160, 513, 32)]
    parts = np.concatenate(arr).astype("f8")
    return tuple(facts(parts[:, -32 - n : -32], parts[:, -32:]) for n in (32, 128))


def task(paths, n):
    truth = facts(*split(paths["true"], n))
    out = dict(n=len(truth), classes=np.bincount(truth + 2, minlength=5).tolist())
    for name, x in paths.items():
        out[name] = card(truth, facts(*split(x, n)))
    return out


def changed_cases(paths):
    a, b = change(paths["true"])
    flip = (a * b > 0) & (a != b)
    out = dict(
        total=len(flip),
        same_direction=int((a * b > 0).sum()),
        different=int(flip.sum()),
        by_pattern={},
    )
    for i, j in zip(a[flip], b[flip]):
        k = f"{i}/{j}"
        out["by_pattern"][k] = out["by_pattern"].get(k, 0) + 1
    for name, x in paths.items():
        aa, bb = change(x)
        out[name] = int((flip & (aa == a) & (bb == b)).sum())
    return out


def sign_stats(x, y, s):
    def test(price):
        legs = np.diff(np.log(price), axis=1) * 1e4
        sig = np.sign(legs) * (np.abs(legs) > 0.5)
        left, right = sig[:, :-1], sig[:, 1:]
        return np.where(left * right < 0, left, 0), left * right == 0, left * right > 0

    if y.min() <= 0:
        raise ValueError("Invalid price")
    truth, flat, trend = test(x)
    called = test(y)[0]
    mid = (np.arange(1, 511) >= s.start) & (np.arange(1, 511) < s.stop)

    def rate(p, q):
        mask = q & mid
        return float((p & mask).sum() / mask.sum()) if mask.any() else None

    return dict(
        price=float((abs(y[:, s] / x[:, s] - 1) * 1e4).mean()),
        quiet=rate(called != 0, flat),
        trend=rate(called != 0, trend),
        recall=[rate(called == k, truth == k) for k in (1, -1)],
        precision=[rate(truth == k, called == k) for k in (1, -1)],
        net_recall=rate(truth == called, truth != 0),
    )


def grid(truth, old, new, delta):
    # Both inputs are predicted values. No actual close is used in the adjustment.
    e = np.log(new[:, 31::32] / old[:, 31::32])
    x = np.arange(1, 513)
    coarse = old * np.exp(
        np.stack([np.interp(x, np.arange(0, 513, 32), np.r_[0, row]) for row in e])
    )
    snapped = np.rint(coarse / delta) * delta
    increments = np.rint(np.diff(coarse, axis=1) / delta) * delta
    rebuilt = np.c_[coarse[:, 0], coarse[:, :1] + np.cumsum(increments, axis=1)]
    out = {}
    for name, p in dict(
        old=old, free=new, coarse=coarse, snap_price=snapped, snap_move=rebuilt
    ).items():
        out[name] = {
            part: sign_stats(truth, p, sl)
            for part, sl in [("middle", slice(255, 447)), ("whole", slice(0, 512))]
        }
        for band, metrics in out[name].items():
            metrics["turn_guard"] = bool(
                max(metrics["quiet"], metrics["trend"]) <= 0.15
                and all(
                    cur >= before - 0.02
                    for stat in ("precision", "recall")
                    for cur, before in zip(metrics[stat], out["old"][band][stat])
                )
            )
    return out


def pair_auc(positive, negative):
    # Lower is better.
    n = np.sort(negative)
    return float(
        1
        - (n.searchsorted(positive, "left") + n.searchsorted(positive, "right")).mean()
        / (2 * len(n))
    )


def distance_rows(features, cosine):
    q = features.reshape(len(features), -1).astype("f8")
    if cosine:
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        if norm.min() <= 0:
            raise ValueError("Empty shape")
        q = q / norm
    return q


def retrieve(raw, ordinal, states, prod, times, blocks):
    # History questions only. The event and rank encoders store the same interval addresses.
    loc = raw.reshape(-1, 128, 4)
    a, b = split(raw[:, :, 3], 64)
    idx = np.flatnonzero(facts(a, b) != 0)
    rel = facts(a, b)[idx]
    labels = np.abs(rel)
    side = np.sign(rel)
    groups = np.repeat(blocks, 4)[idx]
    symbols = np.repeat(prod, 4)[idx]
    t = times.reshape(-1, 128)[idx]
    z = np.log(loc[idx])
    lo = z[:, :, 2].min(1)
    span = z[:, :, 1].max(1) - lo
    feat = {}
    feat["raw"] = distance_rows((z - lo[:, None, None]) / span[:, None, None], False)
    one = ordinal.astype("f8").reshape(-1, 128)[idx]
    feat["ordinal"] = distance_rows(
        (one - one.min(1, keepdims=True))
        / np.maximum(1, np.ptp(one, axis=1, keepdims=True)),
        False,
    )
    feat["margin"] = (
        (side * z[:, -1, 3] - (side[:, None] * z[:, :64, 3]).max(1)) / span
    )[:, None]
    order = [j for j in range(32) if j not in (31, 14, 2, 0)] + [31, 14, 2, 0]
    for name, mem in states.items():
        rows = mem[:, np.argsort(order), :192]
        feat[name] = distance_rows(rows[:, 3:7].reshape(-1, 192)[idx], True)
        if "event" in name:
            feat["late" + name[-2:]] = distance_rows(
                rows[:, 8:15:2].reshape(-1, 192)[idx], True
            )
            feat["whole" + name[-2:]] = distance_rows(
                np.repeat(rows[:, 0], 4, axis=0)[idx], True
            )
    scores = []
    ids = []
    for i in range(len(idx)):
        mask = (
            (side == side[i])
            & (groups < groups[i])
            & (symbols != symbols[i])
            & (t[:, -1] < t[i, 0])
        )
        y = labels[mask] == labels[i]
        if min(y.sum(), (~y).sum()) < 3:
            continue
        row = []
        for f in feat.values():
            dist = np.square(f[mask] - f[i]).sum(1)
            row.append(pair_auc(dist[y], dist[~y]))
        scores.append(row)
        ids.append(i)
    if not ids:
        return dict(qualified=False, asked=0)
    yy = rel[ids]
    unique, ix = np.unique(groups[ids], return_inverse=True)
    cnt = len(unique)
    count = [int((yy == i).sum()) for i in (-2, -1, 1, 2)]
    out = dict(
        asked=len(ids),
        possible=len(idx),
        by_class=count,
        query_blocks=cnt,
        qualified=bool(min(count) >= 20 and cnt >= 8),
    )
    if min(count) == 0:
        return out
    weight = np.random.default_rng(1512).multinomial(cnt, [1 / cnt] * cnt, size=3000)
    weight = np.vstack([np.ones(cnt), weight])
    sums = np.zeros((len(weight), len(feat)))
    valid = np.ones(len(weight), bool)
    for c in (-2, -1, 1, 2):
        hit = yy == c
        total = np.zeros((cnt, len(feat)))
        np.add.at(total, ix[hit], np.asarray(scores)[hit])
        counts = np.bincount(ix[hit], minlength=cnt)
        den = weight @ counts
        valid &= den > 0
        sums += (weight @ total) / np.maximum(1, den[:, None]) / 4
    sums = sums[valid]
    out["valid_draws"] = len(sums) - 1
    out["macro"] = dict(zip(feat, sums[0].tolist()))
    out["diff"] = {}
    for s in SEEDS:
        for ref in ["raw", "ordinal", "margin", "rank" + s, "late" + s, "whole" + s]:
            gain = (
                sums[:, list(feat).index("event" + s)] - sums[:, list(feat).index(ref)]
            )
            if len(gain) < 2:
                continue
            out["diff"][s + "-" + ref] = [
                float(gain[0]),
                *np.quantile(gain[1:], [0.025, 0.975]).tolist(),
            ]
    out["passes"] = bool(
        out["qualified"]
        and len(sums) > 2850
        and all(
            out["diff"][s + "-" + k][0] >= 0.05 and out["diff"][s + "-" + k][1] > 0
            for s in SEEDS
            for k in ("raw", "ordinal")
        )
    )
    return out


def run(memory, readout, metadata):
    source = json.loads((ROOT / "configs/inputs.json").read_text())
    for label, folder in [("memory", memory), ("readout", readout)]:
        for name, ident in source["files"][label].items():
            if sha(folder / name) != ident:
                raise ValueError(name)
    if sha(metadata) != source["metadata"]:
        raise ValueError("Wrong metadata")
    ticks = tickmap(metadata)
    result = dict()
    for per in [1, 5, 15]:
        states = {}
        path = {}
        sets = {}
        for name in ["event", "rank"]:
            for s in SEEDS:
                with np.load(
                    memory / f"{name}-{s}" / f"prices-{per}.npz", allow_pickle=False
                ) as f:
                    keep = f["whole_block"]
                    if not path:
                        truth = f["true"][keep]
                        path["true"] = truth[:, :, 3]
                        path["ordinal"] = code(path["true"])
                        path["dct"] = f["dct"][keep, :, 3]
                        prod = f["product"][keep]
                        contract = f["contract"][keep]
                        times = f["time"][keep]
                        blocks = f["market_block"][keep]
                    for k, r in [
                        ("true", truth),
                        ("product", prod),
                        ("time", times),
                        ("market_block", blocks),
                        ("contract", contract),
                    ]:
                        np.testing.assert_array_equal(f[k][keep], r)
                    states[name + s] = f["embedding"][keep].astype("f8")
                    if name == "event":
                        path["single" + s] = f["single"][keep, :, 3]
                        path["old" + s] = f["prediction"][keep, :, 3]
        step = np.array([ticks.get(c, np.nan) for c in contract])[:, None]
        scaled = truth / step[:, :, None]
        good = (
            (np.max(abs(scaled - np.rint(scaled)), axis=(1, 2)) < 1.0e-6)
            & np.isfinite(step[:, 0])
            & (step[:, 0] > 0)
        )
        sets["grid_windows"] = int(good.sum())
        sets["windows"] = len(truth)
        sets["products"] = len(np.unique(prod))
        sets["blocks"] = len(np.unique(blocks))
        sets["unique_le256"] = sum(len(np.unique(row)) <= 256 for row in path["true"])
        for s in SEEDS:
            with np.load(readout / s / f"price-{per}.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f["truth"], truth)
                np.testing.assert_array_equal(f["old"][:, :, 3], path["old" + s])
                np.testing.assert_array_equal(f["time"], times)
                for role in ["free", "price", "locked"]:
                    path[role + s] = f[role][:, :, 3]
            if good.any():
                sets["grid" + s] = grid(
                    path["true"][good],
                    path["old" + s][good],
                    path["free" + s][good],
                    step[good],
                )
        sets["phase"] = {str(n): task(path, n) for n in [32, 64, 128, 256]}
        sets["changed"] = changed_cases(path)
        sets["search"] = retrieve(truth, path["ordinal"], states, prod, times, blocks)
        result[str(per)] = sets
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["memory", "readout", "metadata", "output"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if np.__version__ != "2.3.3":
        raise SystemExit("Expected numpy 2.3.3")
    result = run(a.memory, a.readout, a.metadata)
    with a.output.open("x") as f:
        f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(
        "Checked historical development arrays. No training or real model calls.",
        a.output,
    )
