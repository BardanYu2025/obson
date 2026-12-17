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


def assay(bars, runs):
    one = singles(runs, bars, "train", 513)
    twins = timeline(runs, bars, "train", 513)
    report = {}
    byproduct = {}
    for b in [513, 575]:
        q = singles(runs, bars, "development", b)
        t = timeline(runs, bars, "development", b)
        report[str(b)] = dict(
            single=len(q),
            pairs=len(t),
            pair_blocks=len({r[-1] for r in t}),
            single_blocks=len({int(bars["time"][j]) // 40320 for _, j in q}),
        )
    prod = np.asarray([p for p, _ in one])
    bucket = np.array([int(bars["time"][j]) // 40320 for _, j in one])
    rows = []
    for j in range(0, len(one), 512):
        r, v = cut(bars, [k for _, k in one[j : j + 512]])
        Y = np.c_[signs(r), amplitude(v)]
        hits = []
        for n in (24, 256):
            val = np.c_[signs(projection(r, n)), amplitude(projection(v, n))]
            hits.append(Y == val)
        rows.append(np.stack([Y, *hits]))
    y, a, b = np.concatenate(rows, 1)
    mean = blocks(prod, bucket, y[:, :4], a[:, :4], b[:, :4])
    vol = blocks(prod, bucket, y[:, 8], a[:, 8], b[:, 8])
    for p in sorted(set(prod)):
        ix = prod == p
        byproduct[p] = dict(
            n=int(ix.sum()),
            blocks=len(set(bucket[ix])),
            valid=int((y[ix, :4] != 0).sum()),
            dc48_512=[
                float(t[ix, :4][y[ix, :4] != 0].mean())
                if np.any(y[ix, :4] != 0)
                else None
                for t in (a, b)
            ],
        )
    batch = []
    for start in range(0, len(twins), 256):
        subset = twins[start : start + 256]
        r1, _ = cut(bars, [k[3] for k in subset])
        r2, _ = cut(bars, [k[4] for k in subset])
        outcome = signs(r1)
        conflict = outcome * signs(r2) < 0
        # Both sides are scored on the same opposing query. They remain a single paired unit.
        scores = []
        for n in [24, 256]:
            scores.append(
                0.5
                * (
                    (signs(projection(r1, n)) == outcome).astype(float)
                    + (signs(projection(r2, n)) == signs(r2))
                )
            )
        batch.append(np.stack([np.where(conflict, outcome, 0), *scores]))
    y, a, b = np.concatenate(batch, 1)
    opp = blocks(
        np.array([r[0] for r in twins]), np.array([r[-1] for r in twins]), y, a, b
    )
    report.update(
        train_single=len(one),
        train_pairs=len(twins),
        far=mean,
        profile=vol,
        opposed=opp,
        products=byproduct,
    )
    # The same 7 physical events remain inside every 512-bar subwindow.
    spans = singles(runs, bars, "train", 575)
    all_evt = []
    k = np.arange(64, 512, 64) + 30
    for start in range(0, len(spans), 512):
        row = np.asarray([i for p, i in spans[start : start + 512]])
        z = np.rint(
            bars["quote"][row[:, None, None] + k[None, :, None] + np.arange(-1, 2), 3]
            * 1.0e4
        )
        diff = np.diff(z, axis=-1)
        all_evt.append(
            np.where(diff[..., 0] * diff[..., 1] < 0, np.sign(diff[..., 0]), 0)
        )
    z = np.concatenate(all_evt)
    report["turns"] = dict(
        parents=len(spans),
        maxima=int((z > 0).sum()),
        minima=int((z < 0).sum()),
        other=int((z == 0).sum()),
        per_site_max=(z > 0).sum(0).tolist(),
        per_site_min=(z < 0).sum(0).tolist(),
    )
    return report


if __name__ == "__main__":
    bars, runs = load(Path(sys.argv[1]))
    report = assay(bars, runs)
    report["release"] = sha(ROOT / "release.json")
    folder = ROOT / "runs/market"
    folder.mkdir(exist_ok=False, parents=True)
    (folder / "market.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in report.items() if k != "products"})
