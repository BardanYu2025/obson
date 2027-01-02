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


def mirror():
    i = np.arange(36)
    return 4 * (8 - i // 4) + 2 * (i % 2) + (i % 4) // 2


def trials(a):
    o, h, lo, c = (a[:, :, i] for i in range(1, 5))
    dif = np.diff(a[:, :, 0], axis=1) == 1
    g = np.sign(o[:, 1:] - c[:, :-1]) + 1
    b = np.sign(c - o)
    u = (h > np.maximum(o, c)).astype(np.int64)
    lwr = (lo < np.minimum(o, c)).astype(np.int64)
    k = (g * 3 + (b[:, 1:] + 1)) * 4 + 2 * u[:, 1:] + lwr[:, 1:]
    good = dif[:, :-1] & dif[:, 1:] & (b[:, 2:] != 0)
    return k[:, :-1], b[:, 2:] > 0, good


def batches(rows):
    for i in range(0, len(rows), 1024):
        yield trials(np.stack([u for _, _, _, u in rows[i : i + 1024]]))


def population(rows):
    bins = np.zeros(72, np.int64)
    for k, y, valid in batches(rows):
        bins += np.bincount((k * 2 + y)[valid], minlength=72)
    bins = bins.reshape(36, 2)
    p = (bins[:, 1] + 1.0) / (bins.sum(1) + 2)
    return np.clip(np.rint(p * 4096), 1, 4095) / 4096


def roll(batch, prior):
    k, y, valid = batch
    n, t = k.shape
    keys = mirror()
    ensure(np.array_equal(keys[keys], np.arange(36)), "involution")
    count = np.zeros((n, 36, 2), np.int64)
    names = ("own", "same", "opposite")
    score = {a: np.zeros(n) for a in ("fixed", *names)}
    den = valid.sum(1)
    seen = np.zeros(n, np.int64)
    # Constant prior mass averaged on powers of two up to the length of a record.
    weights = 2.0 ** np.arange(1, 10)
    ll = {a: np.zeros((n, len(weights))) for a in names}
    for i in range(t):
        r = np.flatnonzero(valid[:, i])
        if not len(r):
            continue
        j = k[r, i]
        d = keys[j]
        b = y[r, i].astype(np.int64)
        prob = np.where(b, prior[j], 1 - prior[j])
        score["fixed"][r] -= np.log2(prob)
        own = count[r, j]
        near = count[r, d] * (d != j)[:, None]
        seen[r] += near.sum(1) > 0
        for name, v in zip(names, (own, own + near, own + near[:, ::-1]), strict=True):
            num = v[np.arange(len(r)), b, None] + prob[:, None] * weights
            denom = v.sum(1)[:, None] + weights
            ll[name][r] += np.log2(num / denom).astype(float)
        count[r, j, b] += 1
    for name in names:
        value = np.logaddexp2.reduce(ll[name], axis=1) - np.log2(len(weights))
        # Equal prior for static and adaptive. Whole-window probability, no model selection.
        score[name] = 1 - np.logaddexp2(-score["fixed"], value)
        ensure(np.all(score[name] - score["fixed"] <= 1.00000001), "regret")
    return den, seen, score


def market(rows, prior):
    batches_done = [roll(batch, prior) for batch in batches(rows)]
    n = np.concatenate([z[0] for z in batches_done])
    seen = np.concatenate([z[1] for z in batches_done])
    cost = {
        k: np.concatenate([z[-1][k] for z in batches_done]) for k in batches_done[0][-1]
    }
    valid = n > 0
    meta, measure = stats(rows, np.flatnonzero(valid))
    paired = {}
    for x, z in (
        ("fixed", "own"),
        ("fixed", "same"),
        ("fixed", "opposite"),
        ("own", "opposite"),
        ("same", "opposite"),
    ):
        a = (cost[x] - cost[z])[valid]
        q = measure(a)
        q["bits_per_window"] = q.pop("per_question")
        q["bits_per_event"] = float(a.sum() / n.sum())
        paired[x + "__" + z] = q
    passed = all(v["stable"] for k, v in paired.items() if k.endswith("__opposite"))
    return dict(
        **meta,
        total=len(n),
        qualified=int(np.sum(valid)),
        n_events=int(n.sum()),
        prior_opposite=int(seen.sum()),
        bits_per_event={k: float(v.sum() / n.sum()) for k, v in cost.items()},
        primary=passed,
        paired=paired,
    )


def study(panels):
    prior = population(panels["early"])
    out = {k: market(panels[k], prior) for k in COUNTS}
    out["early"] = len(panels["early"])
    out["prior_units"] = (prior * 4096).astype(int).tolist()
    out["primary"] = all(out[k]["primary"] for k in COUNTS)
    return out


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
