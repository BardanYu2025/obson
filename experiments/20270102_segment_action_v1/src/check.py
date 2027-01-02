"""Frozen CPU algebra only. Same observations. Never reads model weights."""

from pathlib import Path
import sys
import numpy as np
from action import (
    between,
    encode,
    fields,
    prices,
    read_price,
    sign,
    signature,
    training_fit,
    truth,
)
from controls import demonstration
from base import ROOT, read, ensure, sha, digest, save
from windows import collect, addresses


def streams(rows, ix, n):
    for start in range(0, len(rows), 256):
        raw = np.stack([r[3] for r in rows[start : start + 256]])
        sel = ix[(ix[:, 0] >= start) & (ix[:, 0] < start + len(raw))].copy()
        sel[:, 0] -= start
        ind = sel[:, 0, None], sel[:, 1, None] + np.arange(-1, n)
        ensure(np.all(np.diff(raw[ind][:, :, 0], axis=1) == 1), "session")
        p = prices(raw[:, :, 1:])
        yield p, fields(p), sel


def local(x, ix, n):
    return x[ix[:, 0, None], ix[:, 1, None] + np.arange(n)]


def fit(rows):
    ix, prods = addresses(rows, 32)
    data = []
    for p, x, m in streams(rows, ix, 32):
        ans = truth(p, m, 32)[0]
        v = signature(local(x, m, 32))[:, -1, 3:]
        data.append((v, ans))
    a, y = map(np.concatenate, zip(*data))
    stats = dict(
        n=len(ix),
        first=int(ix[:, 2].min()),
        last=int(ix[:, 2].max()),
        products=prods,
        addresses=digest(ix.tolist()),
        models={},
    )
    writers = {}
    for name, ids in [("clock", [0, 3, 5, 6]), ("joint", list(range(7)))]:
        q, curve, val = training_fit(a, y, ids)
        ensure(
            abs(q[0]) > 1.0e-12 and curve.sum() > 0, "singular or indeterminate phase"
        )
        writers[name] = (q, curve)
        stats["models"][name] = dict(spectral=val.tolist())
    for name, q in [
        ("fixed", [1, 0, 0, 1, 0, 0, 0]),
        ("sum", [1, 0, 0, 0, 0, 0, 0]),
        ("ablated", writers["joint"][0] * [1, 0, 0, 1, 0, 1, 1]),
    ]:
        q = np.array(q, dtype=float)
        h = a @ q
        curve = h @ y / (h @ h)
        if curve.sum() < 0:
            curve = -curve
            q = -q
        writers[name] = (q, curve)
    for name, (q, curve) in writers.items():
        res = y - (a @ q)[:, None] * curve
        score = 1.0 - (res * res).sum() / (y * y).sum()
        model = stats["models"].setdefault(name, {})
        if "spectral" in model:
            ensure(abs(score - model["spectral"][0]) < 1e-9, "fit mismatch")
        model.update(
            q=q.tolist(),
            curve=curve.tolist(),
            value=float(score),
            sensitivity=float(np.linalg.norm(q[1:]) / abs(q[0])),
        )
    sizes = np.bincount(np.unique(ix[:, 2], return_inverse=True)[1])
    ensure(
        len(prods) >= 4 and len(ix) >= 500 and sizes.sum() ** 2 >= 16 * (sizes @ sizes),
        "early",
    )
    return writers, stats


def block(meta, values):
    _, b = np.unique(meta[:, 2], return_inverse=True)
    _, p = np.unique(meta[:, 3], return_inverse=True)
    size = np.bincount(b)
    count = len(size)
    eff = float(len(b) ** 2 / (size @ size))
    enough = len(p) >= 500 and eff >= 16 and count >= 16 and len(np.unique(p)) >= 4
    rnd = np.random.default_rng(117).integers(0, count, (4096, count))
    denominator = size[rnd].sum(1)
    out = {}
    for key, v in values.items():
        ensure(len(v) == len(p) and np.isfinite(v).all(), "score")
        by = np.bincount(b, weights=v)
        pr = np.bincount(p, weights=v)
        live = np.bincount(p) > 0
        pr = pr[live]
        lo, hi = np.quantile(by[rnd].sum(1) / denominator, [0.025, 0.975])
        out[key] = dict(
            mean=float(np.mean(v)),
            lo=float(lo),
            hi=float(hi),
            blocks_positive=int((by > 0).sum()),
            products_positive=int((pr > 0).sum()),
            product_mean=float((pr / np.bincount(p)[live]).mean()),
            block_mean=float((by / size).mean()),
            stable=bool(
                enough
                and lo > 0
                and 2 * (by > 0).sum() > count
                and 2 * (pr > 0).sum() > len(pr)
                and by.sum() > max(by.max(), pr.max())
            ),
        )
    return dict(blocks=count, effective=eff, eligible=enough, stats=out)


def parts(z, m, n, q):
    i, k = m[:, 0], m[:, 1] - 1
    return between(z[i, k], k + 1, z[i, k + n], k + n + 1, q)[:, 3]


def batch(p, x, m, n, writers, check):
    s = signature(x)
    y, count, extent, raw = truth(p, m, n)
    region = local(x, m, n)
    shared = signature(region)[:, -1]
    # A_uv = mean_v T_u - mean_u T_v + A_centered. Privileged mechanism check.
    centered = region.copy()
    centered[:, :, :3] -= region[:, :, :3].mean(1, keepdims=True)
    residual = signature(centered)[:, -1, [4, 5, 7]]
    i, j = np.triu_indices(3, 1)
    mean = shared[:, :3] / n
    time = shared[:, [6, 8, 9]]
    ensure(
        np.allclose(
            shared[:, [4, 5, 7]],
            mean[:, j] * time[:, i] - mean[:, i] * time[:, j] + residual,
            atol=1e-8,
            rtol=1e-9,
        ),
        "centered order",
    )
    q = writers["joint"][0]
    without = shared[:, 3:] @ q - residual @ q[[1, 2, 4]]
    signals = {"raw": raw, "means": sign(without)}
    vals = {"count_ties": (count == 0) * 1.0, "extent_ties": (extent == 0) * 1.0}
    precise = {}
    for name, (q, curve) in writers.items():
        z = encode(s, q)
        v = parts(z, m, n, q)
        pre = encode(s, q, float)
        full = parts(pre, m, n, q)
        h = shared[:, 3:] @ q
        ensure(np.allclose(h, full, rtol=1.0e-9, atol=1.0e-8), "composition")
        signals[name] = sign(v)
        vals[name + "_sign_drift"] = 1.0 * (sign(v) != sign(full))
        vals[name + "_mse"] = np.square(y - (v * 32 / n)[:, None] * curve).mean(1)
        if check:
            err = np.max(abs(read_price(z, q) - p), axis=2)
            exact = np.max(abs(read_price(pre, q) - p))
            precise[name] = np.stack(
                [
                    err.max(1),
                    err.sum(1),
                    (err > 0.5).sum(1),
                    err[:, :128].sum(1),
                    err[:, -128:].sum(1),
                    np.full(len(p), exact),
                ],
                1,
            )
    v = shared[:, 6]
    signals["pure"] = sign(v)
    ensure(
        np.allclose(
            v,
            2
            * (
                np.cumsum(region[:, :, 0], axis=1)
                - np.arange(1, n + 1) / n * region[:, :, 0].sum(1, keepdims=True)
            ).sum(1),
            rtol=1e-9,
            atol=1e-8,
        ),
        "time identity",
    )
    vals["question_alignment_half"] = 0.5 * count * extent
    vals["joint_true_residual_flip"] = 1.0 * (
        sign(without) != sign(shared[:, 3:] @ writers["joint"][0])
    )
    vals["empty_mse"] = np.square(y).mean(1)
    for key, target in [("count", count), ("extent", extent)]:
        for name, pred in signals.items():
            vals[key + "_" + name] = 0.5 * target * pred
            vals[key + "_joint_minus_" + name] = (
                0.5 * target * (signals["joint"] - pred)
            )
            vals[key + "_fixed_minus_" + name] = (
                0.5 * target * (signals["fixed"] - pred)
            )
    for name, pred in signals.items():
        vals["flip_" + name] = 1.0 * (signals["joint"] != pred)
    for name in writers:
        vals["gain_" + name] = vals[name + "_mse"] - vals["joint_mse"]
    return vals, precise


def audit(rows, n, writers, early):
    ix, prods = addresses(rows, n)
    results = []
    prices_ = []
    ensure(early["last"] + 1 < int(ix[:, 2].min()), "split")
    for p, x, m in streams(rows, ix, n):
        v, w = batch(p, x, m, n, writers, n == 64)
        results.append(v)
        prices_.append(w)
    values = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
    price = {}
    for name in prices_[0]:
        err = np.concatenate([r[name] for r in prices_])
        ensure(len(err) == len(rows) and np.isfinite(err).all(), "price coverage")
        price[name] = dict(
            mothers=len(err),
            bars=len(err) * 512,
            failed_bars=int(err[:, 2].sum()),
            bad_windows=int((err[:, 2] > 0).sum()),
            mae_max_per_bar=float(err[:, 1].mean() / 512),
            early128=float(err[:, 3].mean() / 128),
            recent128=float(err[:, 4].mean() / 128),
            max_bp=float(err[:, 0].max()),
            max64=float(err[:, 5].max()),
            pass_price=bool(err[:, 0].max() <= 0.5 and err[:, 5].max() < 1e-5),
        )
    out = block(ix, values)
    # Never filter the primary panel by morphology. Separate diagnostic by quiet/active within product.
    scales = np.concatenate(
        [local(x, m, n)[:, :, 2].sum(1) for _, x, m in streams(rows, ix, n)]
    )
    quiet = np.zeros(len(scales), dtype=bool)
    for k in np.unique(ix[:, 3]):
        pick = ix[:, 3] == k
        quiet[pick] = scales[pick] <= np.median(scales[pick])
    out["diagnostic"] = {
        k: dict(
            n=int(pick.sum()),
            values={
                f: float(v[pick].mean())
                for f, v in values.items()
                if f
                in (
                    "count_joint",
                    "extent_joint",
                    "count_joint_minus_fixed",
                    "extent_joint_minus_fixed",
                    "flip_pure",
                    "joint_true_residual_flip",
                )
            },
        )
        for k, pick in [("lower", quiet), ("upper", ~quiet)]
        if pick.any()
    }

    def stable(key):
        return out["stats"][key]["stable"]

    natural = ["count", "extent"]
    out.update(
        n=len(ix),
        products=prods,
        first=int(ix[:, 2].min()),
        last=int(ix[:, 2].max()),
        addresses=digest(ix.tolist()),
        mothers=int(len(np.unique(ix[:, 0]))),
        price=price,
        access=all(
            stable(k + "_" + a) and stable(k + "_" + a + "_minus_raw")
            for k in natural
            for a in ["joint", "fixed"]
        ),
        extra=all(
            stable(k + "_joint_minus_" + a)
            for k in natural
            for a in ["raw", "pure", "sum", "fixed", "ablated", "clock"]
        )
        and all(stable("gain_" + a) for a in ["clock", "fixed", "ablated", "sum"]),
    )
    return out


def main(tape, pack, out):
    rel = ROOT / "release.json"
    ensure(not out.exists(), "fresh output")
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    toy = demonstration()
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in g]) for k, g in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "addresses")
    writers, early = fit(panels["early"])
    print("Early", early["n"], flush=True)
    later = {}
    for k in ["later", "other"]:
        for n in [64, 96]:
            row = audit(panels[k], n, writers, early)
            later[k + str(n)] = row
            print(k, n, row["n"], row["access"], row["extra"], flush=True)
    gates = {
        k: all(r[k] for r in later.values()) for k in ["eligible", "access", "extra"]
    }
    gates["precision"] = all(
        v["pass_price"] for r in later.values() for v in r["price"].values()
    )
    save(
        out,
        dict(
            release=sha(rel),
            addresses=ids,
            artificial=toy,
            early=early,
            panels=later,
            gates=gates,
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
