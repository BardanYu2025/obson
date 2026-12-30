"""Price-only training windows and comparisons that never see the middle."""

from types import SimpleNamespace
from itertools import combinations
import numpy as np
from base import ROOT, digest, ensure, norm, read, sha, quiet

EPS = 1e-12
LAGS = (1, 2, 4, 8, 16, 32, 64, 128)
PAIRS = np.array(list(combinations(range(5), 2))).T
START, CUT, LIMIT = (
    int(np.datetime64(x, "m").astype(int))
    for x in ("2021-01-01", "2021-04-01", "2022-10-01")
)


def layout():
    rng = np.random.default_rng(21101)
    return [list(map(int, rng.permutation([128, 32, 8]))) for _ in range(3)]


def windows(folder):
    for key, t in read(ROOT / "configs/tape.json")["files"].items():
        f = folder / key
        ensure(f.stat().st_size == t["bytes"] and sha(f) == t["sha256"], key)
    spec = read(ROOT / "configs/rows.json")
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    rows = {"read": [], "transfer": []}
    for p, c, f, s, k, n in read(folder / "runs.json"):
        if s != "train" or f != 1:
            continue
        for j in range(k, k + n - 511, 512):
            ensure(tape[j + 511, 0] < LIMIT, "train split")
            if p in spec["reserved"]:
                rows["transfer"].append((p, c, j))
            elif tape[j, 0] >= START:
                rows["read"].append((p, c, j))
    for k, r in rows.items():
        ensure(dict(n=len(r), addresses=digest(r)) == spec[k], k)
    lib = [r for r in rows["read"] if tape[r[2] + 511, 0] < CUT]
    train = [r for r in rows["read"] if tape[r[2], 0] >= CUT]
    extra = [r for r in rows["transfer"] if tape[r[2], 0] >= CUT]
    allrows = lib + train + extra
    p, c, t = zip(*allrows, strict=True)
    t = np.asarray(t)
    ensure((np.diff(np.sort(t)) >= 512).all(), "offset overlap")
    ids = t[:, None] + np.arange(512)
    tm = tape[ids, 0]
    ensure((np.diff(tm, axis=1) > 0).all(), "time")
    for contract in set(c):
        series = tm[np.asarray(c) == contract]
        ensure(len(np.unique(series)) == series.size, "repeated contract bar")
    ensure(tm[: len(lib), -1].max() < tm[len(lib) :, 0].min(), "cut")
    a = tape[ids, 1:]
    ensure((a > 0).all(), "quotes")
    return SimpleNamespace(
        a=a,
        p=np.asarray(p),
        start=tm[:, 0],
        end=tm[:, -1],
        m=len(lib),
        n=len(train),
        identity=digest(allrows),
        dropped=len(rows["read"]) - len(train) - len(lib),
    )


def raw_edges(x, h):
    return np.sign(x[:, h:] - x[:, :-h]).astype("f8")


def additive_factor(n, lags):
    # Constraint p[0]=0 removes the unique constant null direction.
    lap = np.zeros((n, n))
    for h in lags:
        i = np.arange(n - h)
        w = 1 / ((n - h) * len(lags))
        lap[i, i] += w
        lap[i + h, i + h] += w
        lap[i, i + h] -= w
        lap[i + h, i] -= w
    return np.linalg.inv(np.linalg.cholesky(lap[1:, 1:])).T


def projection(x, factor, lags=LAGS):
    # If L=B'B=CC', dot(B'v C^-T, B'w C^-T) in row notation equals v'Pw.
    n, m = x.shape
    rhs = np.zeros((n, m))
    energy = np.zeros(n)
    for h in lags:
        t = raw_edges(x, h)
        w = 1 / ((m - h) * len(lags))
        rhs[:, h:] += t * w
        rhs[:, :-h] -= t * w
        energy += np.einsum("ij,ij->i", t, t) * w
    return rhs[:, 1:] @ factor, energy


def view(a, widths):
    ensure(sum(widths) == a.shape[1] == 168, "view")
    x = np.log(a / a[:, :1, :1])
    # Independently normalize AN ENTIRE VISIBLE SIDE. No gap crosses a side.
    s = (
        np.sum(x[:, :, 1] - x[:, :, 2], axis=1)
        + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    ) / 168
    scaled = x / np.where(s > 0, s, 1)[:, None, None]
    paths = []
    steps = []
    j = 0
    for w in widths:
        group = scaled[:, j : j + w]
        paths.append(group[:, :, 3:4] - group[:, :1, :1])
        steps.append(np.diff(group, axis=1))
        j += w
    return [paths, steps], x.reshape(len(a), -1), s > 0


def flatten(blocks):
    return np.concatenate([x.reshape(len(x), -1) for x in blocks], axis=1)


def seen(a, orders):
    price = []
    diffs = []
    proj = []
    features = []
    live = []
    factor = additive_factor(168, LAGS)
    for side, widths in zip((a[:, :168], a[:, -168:]), orders[:2], strict=True):
        groups, raw, nonflat = view(side, widths)
        price.append(raw)
        diffs.extend(groups[1])
        proj.append(projection(side[:, :, 3], factor, LAGS)[0])
        features += groups
        live.append(nonflat)
    return (
        dict(
            price=norm(flatten(price)),
            steps=norm(flatten(diffs)),
            curve=norm(flatten(proj)),
        ),
        features,
        live[0] & live[1],
        quiet(a[:, :168]),
    )


def shortlist(v, p, m):
    pools = []
    scores = []
    for k in range(m, len(p), 256):
        sl = slice(k, k + 256)
        sim = v[sl] @ v[:m].T
        sim[p[sl, None] == p[:m]] = -np.inf
        ids = np.argsort(-sim, axis=1, kind="stable")[:, :5]
        cos = np.take_along_axis(sim, ids, axis=1)
        ensure(np.isfinite(cos).all(), "library")
        pools.append(ids)
        scores.append(cos)
    return np.concatenate(pools), np.concatenate(scores)


def legal(start, end, ids):
    i, j = ids[:, PAIRS[0]], ids[:, PAIRS[1]]
    return (end[i] < start[j]) | (end[j] < start[i])


def diffs(v):
    return v[:, PAIRS[0]] - v[:, PAIRS[1]]


def sign(x):
    return np.where(abs(x) > EPS, np.sign(x), 0.0)


def verdict(delta):
    # Positive values favor the first candidate. Both sides require strict support.
    s = sign(delta)
    return (
        (s.min(2) >= 0) & (s[:, :, :2].max(2) > 0) & (s[:, :, 2:].max(2) > 0)
    ).astype(int) - (
        (s.max(2) <= 0) & (s[:, :, :2].min(2) < 0) & (s[:, :, 2:].min(2) < 0)
    ).astype(int)


def compare(items, q, ids, shift=False):
    # Return MSE and squared energy by group and horizon. No cross-window fitting.
    d = np.zeros((len(q), ids.shape[1], len(items), 3))
    energy = np.zeros_like(d)
    for j, group in enumerate(items):
        for k, x in enumerate(group):
            n = np.mean(x * x, axis=(1, 2))
            energy[:, :, j, k] = n[ids]
            for i in range(0, len(q), 128):
                sl = slice(i, i + 128)
                a = x[q[sl]]
                if shift:
                    a = np.roll(a, x.shape[1] // 2, axis=1)
                e = a[:, None] - x[ids[sl]]
                d[sl, :, j, k] = np.mean(e * e, axis=(2, 3))
    return d, energy


def decisions(w, orders):
    vectors, features, live, complex_rows = seen(w.a, orders)
    q = np.arange(w.m, len(w.a))
    ids, cos = shortlist(vectors["price"], w.p, w.m)
    ok = legal(w.start, w.end, ids)
    allow = live[q, None] & live[ids[:, PAIRS[0]]] & live[ids[:, PAIRS[1]]] & ok
    distances, energy = compare(features, q, ids)
    delta = -diffs(distances)
    costs = delta.mean(3)
    y = verdict(costs) * allow
    total = sign(costs.sum(2))
    ensure((total[y != 0] == y[y != 0]).all(), "additive witness")
    fine = ((sign(delta) * y[:, :, None, None] >= 0).all((2, 3))) & (y != 0)
    moved = verdict(-diffs(compare(features, q, ids, True)[0].mean(3))) * allow
    other = {"random": np.zeros_like(y), "price": sign(diffs(cos))}
    for k in ("steps", "curve"):
        v = vectors[k]
        sim = np.einsum("ij,ikj->ik", v[q], v[ids])
        other[k] = sign(diffs(sim))
    other["energy"] = sign(-diffs(energy.mean(3).sum(2)))
    near = np.zeros_like(ok)
    near[np.arange(len(q)), np.where(ok, abs(diffs(cos)), np.inf).argmin(1)] = True
    return dict(
        q=q,
        ids=ids,
        ok=ok,
        near=near & ok,
        live=allow,
        complex=complex_rows[q],
        y=y,
        fine=fine,
        moved=moved,
        other=other,
        total=total,
    )


def interior(a, widths):
    j = widths.index(128)
    i = sum(widths[:j])
    b = a[:, i : i + 128]
    order = []
    for s in (8, 32):
        r = np.sign(b[:, s - 1 :: s, 3] - b[:, ::s, 0])
        order.append((r - r.mean(1, keepdims=True)) / np.sqrt(4 * r.shape[1]))
    x = b.reshape(len(b), 16, 8, 4)[:, :, 1:7, 3]
    u = np.sign(np.diff(x, axis=2))
    t = np.where(u[:, :, :-1] * u[:, :, 1:] < 0, u[:, :, :-1], 0)
    return flatten(order), flatten([t - t.mean(1, keepdims=True)]) / np.sqrt(2 * 16 * 4)


def hidden(a, orders, q, ids):
    # API receives the third panel only. The four-bar guards are outside the argument.
    features, _, _ = view(a, orders[2])
    d = compare(features, q, ids)[0].mean(3).sum(2)
    answer = {"error": sign(-diffs(d))}
    for name, v in zip(("order", "turns"), interior(a, orders[2]), strict=True):
        sim = np.einsum("ij,ikj->ik", v[q], v[ids])
        answer[name] = 100 * diffs(sim)
    return answer
