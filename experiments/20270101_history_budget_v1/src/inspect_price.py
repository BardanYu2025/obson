"""Frozen price moment calculations. No neural fitting or future. NumPy float64."""

from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
from base import ROOT, digest, ensure, read, save, sha
from frames import CUT, forbidden, parent_runs

SPAN = 28 * 1440
BATCH = 128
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


def logbars(rows):
    q = np.stack([u[:, 1:] for p, c, i, u in rows]).astype(float)
    return 1.0e4 * np.log(q / q[:, :1, :1])


BREAK = int(np.datetime64("2020-01-01", "m").astype(int))
NAMES = ("local", "scale", "bag", "old", "wrong_query", "interlace", "joint")
BASE = "bag"
W = (8, 32)


def coarse(t):
    return np.stack(
        (t[..., 0, 0], t[..., 1].max(-1), t[..., 2].min(-1), t[..., -1, 3]), -1
    )


def unit(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def vec(*arr):
    return np.concatenate([x.reshape(len(x), -1) for x in arr], axis=1)


def cross(a, b):
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def features(c):
    # c only contains the visible coarse record including the first half
    n, m, _ = c.shape
    assert m in (16, 64)
    j = m // 2
    o, h, bottom, z = c.transpose(2, 0, 1)
    w = h - bottom
    u = np.stack((unit(o - bottom, w) - 0.5, unit(z - bottom, w) - 0.5), -1)
    u[w == 0] = 0
    q = u[:, j:].reshape(-1, 2)
    p = u[:, j - 1 : -1].reshape(-1, 2)
    x, y = q.T
    r = w[:, j:].reshape(-1)
    log = np.log1p(r)
    pos = np.tile(np.arange(j) / j, n)
    one = np.ones(len(x))
    basic = vec(
        one,
        x,
        y,
        x * x,
        x * y,
        y * y,
        x**3,
        x * x * y,
        x * y * y,
        y**3,
        log,
        log**2,
        log * x,
        log * y,
        r == 0,
        pos,
        pos**2,
    )
    idx = np.arange(j, m)[:, None] + np.arange(-8, 0)
    gap = np.abs(o[:, 1:] - z[:, :-1])
    v = np.stack((np.log1p(w[:, idx]), np.log1p(gap[:, idx])), -1).reshape(-1, 16)
    scale = vec(basic, v, cross(v, q))
    key = u[:, idx].reshape(-1, 8, 2)
    bank = key[:, :6]
    recent = key[:, 6:].reshape(-1, 4)
    unordered = vec(
        bank.mean(1), (bank * bank).mean(1), (bank[:, :, 0] * bank[:, :, 1]).mean(1)
    )
    b = vec(recent, unordered)
    bag = vec(scale, b, cross(b, q))
    contrast = bank[:, 3:].mean(1) - bank[:, :3].mean(1)
    alternate = bank[:, 1::2].mean(1) - bank[:, ::2].mean(1)
    # Both main effects are shared before the three matched interactions.
    old = vec(bag, contrast, alternate)
    return dict(
        local=basic,
        scale=scale,
        bag=bag,
        old=old,
        wrong_query=vec(old, cross(contrast, p)),
        interlace=vec(old, cross(alternate, q)),
        joint=vec(old, cross(contrast, q)),
    )


def batch(rows, d):
    for i in range(0, len(rows), BATCH):
        q = logbars(rows[i : i + BATCH])
        t = q.reshape(len(q), 512 // d, d, 4)
        c = coarse(t)
        visible = c[:, 256 // d :].reshape(-1, 4)
        w = visible[:, 1] - visible[:, 2]
        raw = t[:, 256 // d :].reshape(-1, d, 4)
        target = unit(raw - visible[:, None, 2:3], w[:, None, None])
        yield q, features(c), target, visible, w


def legal(x, c):
    # Unit coordinates. First O and final C are already paid for.
    r = np.clip(x, 0, 1)
    h = c[:, 1] - c[:, 2]
    r[:, 0, 0] = unit(c[:, 0] - c[:, 2], h)
    r[:, -1, 3] = unit(c[:, 3] - c[:, 2], h)
    r[:, :, 1] = np.maximum(r[:, :, 1], np.maximum(r[:, :, 0], r[:, :, 3]))
    r[:, :, 2] = np.minimum(r[:, :, 2], np.minimum(r[:, :, 0], r[:, :, 3]))
    r[h == 0] = 0
    return r


def prices(x, c):
    return c[:, None, 2:3] + (c[:, None, 1:2] - c[:, None, 2:3]) * x


def fit(rows, d, prior=None):
    # One pass of sufficient statistics. Independent shape/uncertainty periods.
    xx, xy = {}, {}
    for _, f, y, c, w in batch(rows, d):
        if prior is None:
            t = y.reshape(len(y), -1)
        else:
            b = legal((f[BASE] @ prior[BASE]).reshape(y.shape), c)
            t = ((y - b) ** 2).sum((1, 2))[:, None]
        for name, z in f.items():
            if name not in xx:
                xx[name] = np.zeros((z.shape[1], z.shape[1]))
                xy[name] = np.zeros((z.shape[1], t.shape[1]))
            xx[name] += z.T @ z
            xy[name] += z.T @ t
    result = {}
    for name in NAMES:
        g = xx[name]
        s = np.sqrt(np.maximum(g.diagonal(), 1e-30))[:, None]
        result[name] = (
            np.linalg.pinv(g / s / s.T, rcond=1e-10, hermitian=True) @ (xy[name] / s)
        ) / s
        ensure(np.isfinite(result[name]).all(), "moments")
    return result


def pick(score):
    # score per window, re-evaluated from paid values only
    a = np.argsort(-score, axis=1, kind="stable")[:, : score.shape[1] // 2]
    result = np.zeros_like(score, dtype=bool)
    np.put_along_axis(result, a, True, axis=1)
    return result


def predict(c, f, mu, risk, d):
    n = len(c) // (256 // d)
    w = c[:, 1] - c[:, 2]
    price = {k: legal((v @ mu[k]).reshape(len(v), d, 4), c) for k, v in f.items()}
    # All rankings use the same price estimate, including the width baseline.
    scores = {
        k: (w**2 * np.maximum((v @ risk[k]).ravel(), 0)).reshape(n, -1)
        for k, v in f.items()
    }
    scores["width"] = (w * w).reshape(n, -1)
    scores["first"] = np.zeros_like(scores["width"])
    return price, {k: pick(v) for k, v in scores.items()}


def turning(q, out):
    # Centres in last half, including the first target and excluding final bar.
    def peaks(a):
        v = np.diff(a[:, 255:, 3], axis=1)
        e = 1e-9
        return ((v[:, :-1] > e) & (v[:, 1:] < -e)).astype(int) - (
            (v[:, :-1] < -e) & (v[:, 1:] > e)
        ).astype(int)

    actual = peaks(q)
    guess = peaks(out)
    dr = np.abs(np.diff(q[:, 255:, 3], axis=1))
    strength = np.minimum(dr[:, :-1], dr[:, 1:]) * (actual != 0)
    idx = strength.argmax(1)
    ii = np.arange(len(q))
    ok = strength[ii, idx] > 0
    return dict(
        eligible=ok,
        hit=ok & (guess[ii, idx] == actual[ii, idx]),
        false=((guess != 0) & (actual != guess)).sum(1),
        turns=(actual != 0).sum(1),
        recovered=((actual != 0) & (actual == guess)).sum(1),
    )


def evaluate(rows, d, mu, risk):
    curves = defaultdict(list)
    for q, f, y, c, w in batch(rows, d):
        n = len(q)
        out, masks = predict(c, f, mu, risk, d)

        def err(x):
            return ((x - y) ** 2).sum((1, 2))

        base = out[BASE]
        E = (err(base) * w**2).reshape(n, -1)
        masks["oracle"] = pick(E)
        for phase, arms in [("guess", out), ("spend", masks)]:
            for k, v in arms.items():
                x = v if phase == "guess" else np.where(v.reshape(-1, 1, 1), y, base)
                use = np.zeros_like(E, dtype=bool) if phase == "guess" else v
                if phase == "spend":
                    ensure(np.all(use.sum(1) == 128 // d), "read budget")
                    ensure(
                        np.allclose(x[v.ravel()], y[v.ravel()], rtol=0, atol=0),
                        "paid prices",
                    )
                est = prices(x, c).reshape(n, 256, 4)
                # Exact values at selected addresses; accounts for finite-precision ties.
                full = q.copy()
                full[:, 256:] = np.where(
                    np.repeat(use, d, axis=1)[:, :, None], q[:, 256:], est
                )
                ensure(np.array_equal(full[:, :256], q[:, :256]), "old history")
                raw = ((full[:, 256:] - q[:, 256:]) ** 2).sum((1, 2))
                if phase == "spend":
                    ensure(
                        np.allclose(raw, (E * ~v).sum(1), rtol=1e-9, atol=1e-7),
                        "allocation",
                    )
                stats = turning(q, full)
                stats.update(raw=raw, norm=err(x).reshape(n, -1).sum(1))
                if phase == "spend":
                    stats.update(changed=(use != masks[BASE]).sum(1) / use.shape[1])
                for term, t in stats.items():
                    curves[(phase, k, term)].append(t)
    a = {k: np.concatenate(v) for k, v in curves.items()}
    groups = dict(
        product=np.array([p for p, c, i, v in rows]),
        block=np.array([v[-1, 0] // SPAN for p, c, i, v in rows]),
    )

    def diff(z):
        item = {}
        for name, ids in groups.items():
            cells = [z[ids == i] for i in np.unique(ids)]
            sums = np.asarray([x.sum() for x in cells])
            item[name] = dict(
                n=len(sums),
                wins=int((sums > 0).sum()),
                worst_delete=float((sums.sum() - sums.max()) / len(z)),
            )
        return dict(mean=float(z.mean()), **item)

    data = {}
    for phase, arms in [("guess", out), ("spend", masks)]:
        summary = {
            k: {
                t: float(v.mean()) if t in ("raw", "norm", "changed") else int(v.sum())
                for (b, r, t), v in a.items()
                if b == phase and r == k
            }
            for k in arms
        }
        comparisons = {}
        for new, old in [("scale", "local"), ("bag", "scale"), ("old", "bag")] + [
            ("joint", k) for k in arms if k != "joint"
        ]:
            comparisons[new + "-" + old] = {
                measure: diff(a[phase, old, measure] - a[phase, new, measure])
                for measure in ("raw", "norm")
            }
        data[phase] = dict(scores=summary, paired=comparisons)
    return data


def main(tape, pack, out):
    ensure(not out.exists(), "output exists")
    rel = ROOT / "release.json"
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "address mismatch")
    first = [r for r in panels["early"] if r[-1][-1, 0] < BREAK]
    scale = [r for r in panels["early"] if r[-1][0, 0] >= BREAK]
    ensure((len(first), len(scale)) == (12352, 3245), "periods")
    result = dict(
        release=sha(rel), addresses=ids, source=len(first), cost=len(scale), panels={}
    )
    for d in W:
        mu = fit(first, d)
        risk = fit(scale, d, mu)
        rr = dict(
            dims={k: len(v) for k, v in mu.items()},
            shapes=digest({k: x.tolist() for k, x in mu.items()}),
            energy=digest({k: x.tolist() for k, x in risk.items()}),
        )
        for k in COUNTS:
            rr[k] = evaluate(panels[k], d, mu, risk)
            print(d, k, len(panels[k]), flush=True)
        result["panels"][str(d)] = rr
    save(out, result)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
