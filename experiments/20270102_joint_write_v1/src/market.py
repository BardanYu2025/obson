"""Fixed probability identities on the historical training split. Never loads a network."""

from pathlib import Path
import sys
import numpy as np
from base import ROOT, ensure, read, save, digest, sha
from frames import CUT, forbidden, parent_runs

COUNTS = {"later": 9901, "other": 2159}


def collect(tape, pack):
    a, groups, held = parent_runs(tape)
    intervals = forbidden(pack)
    panels = {key: [] for key in ("early", "later", "other")}
    for (p, c), by in sorted(groups.items()):
        for start, end in by[1]:
            for i in range(start, end - 511, 512):
                u = a[i : i + 512]
                left, right = u[0, 0], u[-1, 0]
                if any(left < r and right >= low for low, r in intervals[c]):
                    continue
                if left >= CUT:
                    key = "other" if p in held else "later"
                elif right < CUT and p not in held:
                    key = "early"
                else:
                    continue
                o, h, low, cl = u[:, 1:].T
                ensure(
                    (np.diff(u[:, 0]) > 0).all()
                    and (low > 0).all()
                    and (np.maximum(o, cl) <= h).all()
                    and (np.minimum(o, cl) >= low).all(),
                    "physical bars",
                )
                panels[key].append((p, c, i, u))
    for k, n in COUNTS.items():
        ensure(len(panels[k]) == n, k)
    return panels


SPAN = 28 * 1440


def stats(rows, ids):
    _, pr = np.unique([p for p, c, i, u in rows], return_inverse=True)
    _, tm = np.unique([u[-1, 0] // SPAN for p, c, i, u in rows], return_inverse=True)
    _, tm = np.unique(tm[ids], return_inverse=True)
    _, pr = np.unique(pr[ids], return_inverse=True)
    n = np.bincount(tm)
    m = len(n)
    k = int(pr.max() + 1)
    eff = float(n.sum() ** 2 / (n @ n))
    support = eff >= 16 and k >= 4 and len(ids) >= 500
    draw = np.random.default_rng(117).integers(0, m, size=(4096, m))
    den = n[draw].sum(1)

    def measure(vals):
        u = np.bincount(tm, weights=vals)
        v = np.bincount(pr, weights=vals)
        lo, hi = np.quantile(u[draw].sum(1) / den, [0.025, 0.975])
        good = int((u > 0).sum())
        pos = int((v > 0).sum())
        ok = (
            support
            and lo > 0
            and good * 2 > m
            and pos * 2 > k
            and vals.sum() > max(u.max(), v.max())
        )
        return dict(
            bits=float(vals.sum()),
            per_question=float(vals.mean()),
            interval=[float(lo), float(hi)],
            blocks=good,
            products=pos,
            stable=bool(ok),
        )

    return dict(blocks=m, effective=eff, products=k, support=bool(support)), measure


def index(block):
    # Two preceding bodies entirely withheld. Only 16 later bars define c, a, b.
    seq = block.reshape(-1, 18, 5)
    o, h, lo, c = seq[:, :, 1:].transpose(2, 0, 1)
    ok = (np.diff(seq[:, :, 0], axis=1) == 1).all(1)
    y = np.sign(c[:, :2] - o[:, :2])
    ok &= (y != 0).all(1)
    agree = (y[:, 0] == y[:, 1]).astype(int)
    o, h, lo, c = [a[:, 2:] for a in (o, h, lo, c)]
    pair = []
    for j in (0, 8):
        top = h[:, j : j + 4].argmax(1)
        bottom = lo[:, j : j + 4].argmin(1)
        ok &= top != bottom
        pair.append((top < bottom).astype(int))
    front = np.sign(c[:, 0] - o[:, 0]) + 1
    back = np.sign(c[:, -1] - o[:, -1]) + 1
    trend = np.sign(c[:, -1] - o[:, 0]) + 1
    vol = h - lo
    ratio = (vol[:, :8].sum(1) > vol[:, 8:].sum(1)).astype(int)
    context = ((front * 3 + back) * 3 + trend) * 2 + ratio
    code = (context * 2 + pair[0]) * 2 + pair[1]
    return code.reshape(-1, 28), agree.reshape(-1, 28), ok.reshape(-1, 28)


def cohort(rows):
    pieces = [
        index(np.stack([u[:504] for _, _, _, u in rows[i : i + 256]]))
        for i in range(0, len(rows), 256)
    ]
    return tuple(np.vstack(a) for a in zip(*pieces, strict=True))


def smooth(p):
    return p[..., 1] / p.sum(-1)


def additive(h):
    # Keep all 2-way margins. Zero third log contrast is exactly additive conditional logits.
    sign = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0]).reshape(2, 2, 2)
    low = -h[:, sign > 0].min(1)
    r = h[:, sign < 0].min(1)
    for _ in range(42):
        mid = (low + r) * 0.5
        d = h + mid[:, None, None, None] * sign
        g = (np.log(d) * sign).sum((1, 2, 3))
        low, r = np.where(g < 0, mid, low), np.where(g < 0, r, mid)
    z = h + ((low + r) * 0.5)[:, None, None, None] * sign
    ensure((z > 0).all(), "positive")
    for axis in (1, 2, 3):
        ensure(np.allclose(z.sum(axis), h.sum(axis), rtol=0, atol=1e-7), "margins")
    ensure(np.max(np.abs((np.log(z) * sign).sum((1, 2, 3)))) < 1e-5, "logits")
    return z


def tables(batch):
    k, y, v = batch
    counts = np.bincount((2 * k + y)[v], minlength=432).reshape(54, 2, 2, 2)
    h = counts + 1.0
    baseline = additive(h)
    # Symmetric in a,b is a negative control for ordering, not a primary comparator.
    pooled = h + h.swapaxes(1, 2)
    book = dict(
        common=smooth(h.sum((1, 2), keepdims=True)),
        a=smooth(h.sum(2, keepdims=True)),
        b=smooth(h.sum(1, keepdims=True)),
        add=smooth(baseline),
        unordered=smooth(pooled),
        joint=smooth(h),
    )
    arr = {k: np.broadcast_to(v, (54, 2, 2)).ravel().copy() for k, v in book.items()}
    return arr, dict(
        events=int(v.sum()),
        min_cell=int(counts.sum(-1).min()),
        full_strata=int((counts.sum(-1).min((1, 2)) >= 20).sum()),
        counts=counts.tolist(),
    )


def market(rows, book):
    k, y, v = cohort(rows)
    ids = np.flatnonzero(v.any(1))
    support, measure = stats(rows, ids)
    n = int(v.sum())
    cost = {}
    for name, value in book.items():
        p = value[k]
        cost[name] = (-np.log2(np.where(y, p, 1 - p)) * v).sum(1)[ids]
    pairs = {}
    for name in ("common", "a", "b", "add", "unordered"):
        a = measure(cost[name] - cost["joint"])
        a["bits_per_event"] = a["bits"] / n
        a["bits_per_eligible_window"] = a.pop("per_question")
        pairs[name] = a
    return dict(
        **support,
        total=len(k),
        possible=int(v.size),
        qualified=len(ids),
        n_events=n,
        cost_per_event={name: float(x.sum() / n) for name, x in cost.items()},
        pairs=pairs,
        primary=all(pairs[a]["stable"] for a in ("common", "a", "b", "add")),
    )


def study(panels):
    book, meta = tables(cohort(panels["early"]))
    out = {k: market(panels[k], book) for k in COUNTS}
    return dict(
        **out,
        early=len(panels["early"]),
        train=meta,
        primary=all(v["primary"] for v in out.values()),
    )


def main(tape, pack, out):
    ensure(not out.exists(), "output exists")
    rel = ROOT / "release.json"
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "address mismatch")
    result = dict(release=sha(rel), addresses=ids, **study(panels))
    save(out, result)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
