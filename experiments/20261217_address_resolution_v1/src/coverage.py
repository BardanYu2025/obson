"""No neural imports. Fixed arithmetic on training split, counts on development."""

from pathlib import Path
import sys
import json
import numpy as np
from .addresses import singles, timeline, load, sha, ROOT
from .relative import relative

END = np.array([48, 113, 175, 237, 308, 362, 438, 499])


def transform(n):
    q = np.cos(np.pi * (np.arange(512) + 0.5)[:, None] * np.arange(n) / 512) / 16
    q[:, 0] /= 2**0.5
    return q


def projection(x, n):
    w = transform(n)
    return (x @ w) @ w.T


def signs(x, period=31):
    s = x.cumsum(-1)
    return np.sign((s[:, END] - s[:, END - period]).round(9)).astype("i1")


def amplitude(v):
    return np.sign((v[:, 33:80].mean(1) - v[:, 162:209].mean(1)).round(9)).astype("i1")


def blocks(prod, period, target, a, b):
    # Compare per product and sign, with a single cluster for a shared 28-day period.
    target = np.array(target).reshape(len(prod), -1)
    a = np.array(a).reshape(target.shape)
    b = np.array(b).reshape(target.shape)
    cohorts = np.unique(period)
    profile = []
    kept = 0
    for pr in sorted(set(prod)):
        keep = (prod == pr)[:, None]
        ids = [(target == s) & keep for s in (-1, 1)]
        if any(i.sum() == 0 for i in ids):
            continue
        kept += 1
        for mask in ids:
            vals = np.stack([a[mask], b[mask]], 1)
            mu = vals.mean(0)
            t = period[np.nonzero(mask)[0]]
            drift = np.array([(vals[t == x] - mu).sum(0) for x in cohorts]) / len(vals)
            profile.append((mu, drift))
    avg = np.mean([k[0] for k in profile], 0)
    infl = np.mean([k[1] for k in profile], 0)
    B = len(cohorts)
    se = np.linalg.norm(infl[:, 1] - infl[:, 0]) * (B / (B - 1)) ** 0.5
    # Scale from training clusters to 27 equal-information blocks for a sensitivity scenario only.
    se27 = se * (B / 27) ** 0.5
    return dict(
        contributing_parents=int(np.count_nonzero((target != 0).any(1))),
        products=kept,
        blocks=B,
        questions=int(np.count_nonzero(target)),
        zero=int((target == 0).sum()),
        negative=int((target < 0).sum()),
        positive=int((target > 0).sum()),
        overall=[float(u[target != 0].mean()) for u in [a, b]],
        equal_product_balanced=avg.tolist(),
        gap=float(avg[1] - avg[0]),
        proxy_se27=float(se27),
        proxy_mde27=float((2.242 + 0.842) * se27),
    )


def cut(bars, ids):
    q = bars["quote"][np.asarray(ids)[:, None] + np.arange(1, 513), :4]
    x = relative(q)
    r = x[:, :, 0] + x[:, :, 1]
    v = abs(x[:, :, 1]) + x[:, :, 2] + x[:, :, 3]
    expected = np.sign(
        np.rint(q[:, END, 3] * 1.0e4) - np.rint(q[:, END - 31, 3] * 1.0e4)
    )
    if not np.array_equal(signs(r), expected):
        raise ValueError("check units")
    return r, v


def directions(x):
    c = x.cumsum(1)
    return np.sign((c[:, 31:] - c[:, :-31]).round(9)).astype("i1")


def contrasts(x):
    c = np.pad(x.cumsum(1), ((0, 0), (1, 0)))
    segment = (c[:, 47:] - c[:, :-47]) / 47
    return np.sign((segment[:, :81] - segment[:, 129:210]).round(9)).astype("i1")


def compare(prod, clock, rows, ix):
    y, a, b = np.concatenate(rows, 1)
    # Preserve the same slicing, sign convention and cluster-weighted estimator.
    return dict(
        original=blocks(prod, clock, y[:, ix], a[:, ix], b[:, ix]),
        all_positions=blocks(prod, clock, y, a, b),
    )


def main(path):
    bars, runs = load(path)
    one = singles(runs, bars, "train", 513)
    both = timeline(runs, bars, "train", 513)
    pro = np.array([r[0] for r in one])
    when = np.array([int(bars["time"][j]) // 40320 for p, j in one])
    dr, vol = [], []
    for start in range(0, len(one), 384):
        r, v = cut(bars, [j for p, j in one[start : start + 384]])
        d = directions(r)[:, :225]
        h = contrasts(v)
        ds = [d]
        vs = [h]
        for n in (24, 256):
            ds.append(directions(projection(r, n))[:, :225] == d)
            vs.append(contrasts(projection(v, n)) == h)
        dr.append(np.stack(ds))
        vol.append(np.stack(vs))
    result = {
        "far": compare(pro, when, dr, END[:4] - 31),
        "profile": compare(pro, when, vol, [33]),
    }
    del dr, vol
    twin = []
    for start in range(0, len(both), 256):
        pairs = both[start : start + 256]
        a, _ = cut(bars, [r[3] for r in pairs])
        b, _ = cut(bars, [r[4] for r in pairs])
        ad, bd = directions(a), directions(b)
        row = [np.where(ad * bd < 0, ad, 0)]
        for n in (24, 256):
            row.append(
                0.5
                * (
                    (directions(projection(a, n)) == ad).astype(float)
                    + (directions(projection(b, n)) == bd)
                )
            )
        twin.append(np.stack(row))
    result["opposed"] = compare(
        np.array([t[0] for t in both]), np.array([t[-1] for t in both]), twin, END - 31
    )
    result["release"] = sha(ROOT / "release.json")
    result["counts"] = [len(one), len(both)]
    for key, expected in [("far", 124254), ("profile", 32770), ("opposed", 2450)]:
        if result[key]["original"]["questions"] != expected:
            raise ValueError("address mismatch")
    out = ROOT / "runs/price"
    out.mkdir(exist_ok=False, parents=True)
    (out / "coverage.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for k in ("far", "profile", "opposed"):
        print(k, result[k]["all_positions"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
