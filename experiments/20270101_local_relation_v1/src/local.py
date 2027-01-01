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
CUTS = ("near", "far")
GROUPS = (
    "direct",
    "fixed",
    "read",
    "write",
    "reverse",
    "permute",
    "lag",
    "only_q",
    "only_k",
    "read_permute",
    "read_lag",
    "read_only_q",
    "read_only_k",
)
EPS = 1e-9


def blocks(rows):
    for i in range(0, len(rows), BATCH):
        yield logbars(rows[i : i + BATCH])


def header(q):
    p = q.reshape(-1, 128, 4, 4)
    visible = p[:, :, (0, 3), :].reshape(-1, 128, 8)
    anchor = (visible[:, :, 3:4] + visible[:, :, 4:5]) / 2
    z = visible - anchor
    length = np.linalg.norm(z, axis=2, keepdims=True)
    key = np.divide(z, length, out=np.zeros_like(z), where=length != 0)
    local = np.concatenate((z, length, np.ones_like(length)), 2)
    return anchor, local, key


def targets(q):
    return q.reshape(-1, 128, 4, 4)[:, :, 1:3, :].reshape(-1, 128, 8)


def fit_local(rows):
    xx = np.zeros((10, 10))
    xy = np.zeros((10, 8))
    mu = np.zeros(8)
    for q in blocks(rows):
        a, features, f = header(q)
        v = features.reshape(-1, 10)
        xx += v.T @ v
        xy += v.T @ (targets(q) - a).reshape(-1, 8)
        mu += f.sum((0, 1))
    p = np.linalg.pinv(xx, hermitian=True) @ xy
    return p, mu / (len(rows) * 128)


def separate(q, local):
    p, mu = local
    a, features, f = header(q)
    return a + features @ p, f - mu


def grid(t, span):
    b = len(t)
    x = (
        t.reshape(b, 8, 16, 8).swapaxes(1, 2)
        if span == "far"
        else t.reshape(b, 16, 8, 8)
    )
    return x.reshape(-1, 8, 8)


def ungrid(t, span):
    z = t.reshape(-1, 16, 8, 8)
    if span == "far":
        z = z.swapaxes(1, 2)
    return z.reshape(-1, 128, 8)


def split(x):
    return x[:, :7], x[:, 7]


def product(b, x):
    return (b[:, :, None] * x).sum(1)


def encode(x, y, b):
    s = np.sqrt(1 + (b * b).sum(1, keepdims=True))
    detail = (y - product(b, x)) / s
    summary = x + b[:, :, None] * ((y + detail) / (1 + s))[:, None, :]
    return summary, detail


def invert(summary, d, b):
    s = np.sqrt(1 + (b * b).sum(1, keepdims=True))
    y = (d + product(b, summary)) / s
    x = summary - b[:, :, None] * ((y + d) / (1 + s))[:, None, :]
    return np.concatenate([x, y[:, None]], 1)


def direction(rows, span, local):
    # Early training prices only. No learned weights or iteration.
    cov = np.zeros((8, 8))
    joint = np.zeros((7, 8, 8))
    left = np.zeros((7, 8))
    right = np.zeros((7, 8))
    for q in blocks(rows):
        base, f = separate(q, local)
        r = grid(targets(q) - base, span)
        x, y = split(r)
        k, u = split(grid(f, span))
        cov += (r @ r.swapaxes(1, 2)).sum(0)
        h = (x * y[:, None]).sum(2)
        joint += np.einsum("nia,ni,nb->iab", k, h, u, optimize=True)
        left += np.einsum("nia,ni->ia", k, h, optimize=True)
        right += h.T @ u
    cov /= len(rows) * 16
    _, rot = np.linalg.eigh(cov)
    return dict(
        joint=joint / (len(rows) * 16),
        k=left / (len(rows) * 16),
        q=right / (len(rows) * 16),
        lag=cov[:7, 7],
        fixed=rot[:, ::-1].T,
    )


def scores(key, params):
    k, u = split(key)

    def local(v):
        return np.einsum("nia,iab,nb->ni", v, params["joint"], u, optimize=True)

    b = local(k)
    shuffled = local(np.roll(k, 1, axis=1))
    scale = np.linalg.norm(shuffled, axis=1, keepdims=True)
    ratio = np.divide(
        np.linalg.norm(b, axis=1, keepdims=True),
        scale,
        out=np.zeros_like(scale),
        where=scale > 0,
    )
    shuffled = np.where(scale > 0, shuffled * ratio, b)
    return dict(
        write=b,
        permute=shuffled,
        lag=np.broadcast_to(params["lag"], b.shape),
        only_q=u @ params["q"].T,
        only_k=(k * params["k"][None]).sum(-1),
    )


def adjust(rows, span, local, params):
    # One nonnegative scalar per baseline on separate calibration prices.
    moments = defaultdict(lambda: np.zeros(2))
    for q in blocks(rows):
        base, f = separate(q, local)
        x, y = split(grid(targets(q) - base, span))
        for name, v in scores(grid(f, span), params).items():
            if name == "permute":
                continue
            p = product(v, x)
            moments[name] += np.array([(p * y).sum(), (p * p).sum()])
    return {
        k: float(max(0.0, num / den)) if den > 0 else 0.0
        for k, (num, den) in moments.items()
    }


def estimate(r, s, adj, rot):
    x, y = split(r)
    g = rot[:7] @ r
    forecasts = {
        "fixed": rot[:7].T @ g,
        "direct": np.concatenate([x, np.zeros_like(y[:, None])], 1),
    }
    b = s["write"] * adj["write"]
    for key in ("write", "permute", "lag", "only_q", "only_k"):
        v = s[key] * adj["write" if key == "permute" else key]
        forecasts["read" if key == "write" else "read_" + key] = np.concatenate(
            [x, product(v, x)[:, None]], 1
        )
    peak = np.abs(rot.T @ (rot @ r) - r).max()
    for key in ("write", "permute", "reverse", "only_q", "only_k", "lag"):
        v = (
            -b
            if key == "reverse"
            else s[key] * adj["write" if key == "permute" else key]
        )
        h, d = encode(x, y, v)
        restored = invert(h, d, v)
        peak = max(peak, np.abs(restored - r).max())
        forecasts[key] = invert(h, np.zeros_like(d), v)
        err = ((forecasts[key] - r) ** 2).sum((1, 2))
        ensure(np.allclose(err, (d * d).sum(1), rtol=1e-9, atol=1e-8), "projection")
    ensure(peak < 1e-6, "full price precision")
    return forecasts, float(peak)


def turns(a):
    d = np.diff(a[:, :, 3], axis=1)
    return np.where(
        (d[:, :-1] > EPS) & (d[:, 1:] < -EPS),
        1,
        np.where((d[:, :-1] < -EPS) & (d[:, 1:] > EPS), -1, 0),
    )


def details(q, g):
    p = q.reshape(-1, 128, 4, 4).copy()
    p[:, :, 1:3, :] = g.reshape(-1, 128, 2, 4)
    z = p.reshape(-1, 512, 4)
    t = turns(q)
    u = turns(z)
    dr = np.abs(np.diff(q[:, :, 3], axis=1))
    a = np.arange(1, 511)
    # Score at the single strongest truly hidden centre. Visible centres cannot win.
    strength = np.minimum(dr[:, :-1], dr[:, 1:]) * (t != 0) * np.isin(a % 4, [1, 2])
    index = strength.argmax(1)
    rows = np.arange(len(q))
    ok = strength[rows, index] > 0
    op, hi, lo, cl = z.transpose(2, 0, 1)
    return dict(
        strong=int(ok.sum()),
        hit=int((ok & (t[rows, index] == u[rows, index])).sum()),
        turns=int((t != 0).sum()),
        all_hits=int(((t != 0) & (u == t)).sum()),
        false=int(((u != 0) & (u != t)).sum()),
        invalid=int(
            ((hi + EPS < np.maximum(op, cl)) | (lo - EPS > np.minimum(op, cl))).sum()
        ),
    )


def panel(rows, span, local, p, adj):
    curves = defaultdict(list)
    perf = {name: defaultdict(int) for name in GROUPS}
    full = 0.0
    for q in blocks(rows):
        base, f = separate(q, local)
        s = scores(grid(f, span), p)
        r = grid(targets(q) - base, span)
        models, e = estimate(r, s, adj, p["fixed"])
        full = max(e, full)
        x, y = split(r)
        curves["derivative"].append(
            -2 * (product(s["write"], x) * y).reshape(len(q), -1).sum(1)
        )
        for name in GROUPS:
            t = models[name]
            err = ((t - r) ** 2).sum(2).reshape(len(q), 16, 8).sum(1)
            curves[name].append(err.sum(1))
            curves[name + "_old"].append(err[:, :7].sum(1))
            curves[name + "_new"].append(err[:, 7])
            for field, v in details(q, base + ungrid(t, span)).items():
                perf[name][field] += v
    values = {k: np.concatenate(v) for k, v in curves.items()}
    groups = dict(
        product=np.array([p for p, c, i, u in rows]),
        block=np.array([u[-1, 0] // SPAN for p, c, i, u in rows]),
    )

    def compare(delta):
        item = {}
        for k, ids in groups.items():
            costs = [float(delta[ids == i].mean()) for i in np.unique(ids)]
            item[k] = {"wins": sum(d < 0 for d in costs), "n": len(costs)}
        return dict(average=float(delta.mean()), **item)

    paired = {k: compare(values["write"] - values[k]) for k in GROUPS if k != "write"}
    check = {
        k: compare(values["read"] - values[k])
        for k in ("direct", "read_permute", "read_lag", "read_only_q", "read_only_k")
    }
    return dict(
        blind=check,
        n=len(rows),
        peak=full,
        identity=digest(sorted([[p, c, i] for p, c, i, u in rows])),
        mean={k: float(v.mean()) for k, v in values.items()},
        performance=perf,
        comparisons=paired,
        gradient=compare(values["derivative"]),
        read_only=compare(values["read"] - values["direct"]),
    )


def main(tape, pack, out):
    release = ROOT / "release.json"
    for f, h in read(release)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    panels = collect(tape, pack)
    first = [r for r in panels["early"] if r[-1][-1, 0] < BREAK]
    scale = [r for r in panels["early"] if r[-1][0, 0] >= BREAK]
    ensure(first and scale, "split")
    calc = fit_local(first)
    report = dict(
        release=sha(release),
        early=len(first),
        scale=len(scale),
        headers=calc[0].tolist(),
        mu=calc[1].tolist(),
        addresses={
            k: digest([[p, c, i] for p, c, i, u in v]) for k, v in panels.items()
        },
    )
    for span in CUTS:
        p = direction(first, span, calc)
        adj = adjust(scale, span, calc, p)
        results = {key: panel(panels[key], span, calc, p, adj) for key in COUNTS}
        report[span] = dict(
            panels=results,
            alpha=adj,
            moments=digest({k: v.tolist() for k, v in p.items()}),
        )
        print("completed", span, flush=True)
    save(out, report)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
