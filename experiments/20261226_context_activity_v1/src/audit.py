"""Training-period arithmetic only. No encoder, model fitting or forecasts."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CFG = Path(__file__).resolve().parents[1] / "configs"
SOURCE = Path("/Users/bardan/private/tqdata_2015")
BLOCK = 28 * 1440
CUT = np.datetime64("2020-01-01", "m").astype(int)
END = np.datetime64("2022-10-01", "m").astype(int)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def join(files, bars):
    parts = []
    for ref in files:
        path = SOURCE / ref["path"]
        require(path.resolve().is_relative_to(SOURCE.resolve()), "source path")
        require(sha(path) == ref["sha256"], str(path))
        fields = ["open", "high", "low", "close", "volume"]
        tab = pq.read_table(path, columns=["datetime_nano", *fields])
        ns = tab["datetime_nano"].to_numpy()
        require(
            len(ns) == ref["rows"] and (ns % 60_000_000_000 == 0).all(), "inventory"
        )
        t = ns // 60_000_000_000 + 480
        keep = (t < END) & (t >= bars[:, 0].min()) & (t <= bars[:, 0].max())
        parts.append(
            np.column_stack([t[keep], *(tab[k].to_numpy()[keep] for k in fields)])
        )
    a = np.concatenate(parts)
    a = a[a[:, 0].argsort()]
    dupe = np.flatnonzero(np.diff(a[:, 0]) == 0)
    require(np.array_equal(a[dupe], a[dupe + 1], equal_nan=True), "duplicate conflict")
    ix = np.searchsorted(a[:, 0], bars[:, 0])
    require((ix < len(a)).all(), "missing quote")
    rows = a[ix]
    require(np.array_equal(rows[:, 0], bars[:, 0]), "wrong minute")
    require(np.isfinite(rows).all() and (rows[:, 5] >= 0).all(), "invalid source")
    require(np.max(np.abs(rows[:, 1:5] * 1e4 - bars[:, 1:])) < 0.01, "quote mismatch")
    return np.log1p(rows[:, 5])


def panels(inputs):
    for name, ref in json.loads((CFG / "tape.json").read_text())["files"].items():
        require(sha(inputs / name) == ref["sha256"], "tape " + name)
    files = defaultdict(list)
    for f in json.loads(gzip.decompress((CFG / "sources.json.gz").read_bytes()))[
        "files"
    ]:
        files[f["product"], f["contract"]].append(f)
    starts = defaultdict(list)
    for p, c, k, split, j, n in json.loads((inputs / "runs.json").read_text()):
        if k == 1 and split == "train" and n >= 512:
            starts[p, c].extend(range(j, j + n - 511, 512))
    tape = np.memmap(inputs / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    for key, start in sorted(starts.items()):
        w = tape[np.asarray(start)[:, None] + np.arange(512)]
        t = w[:, :, 0]
        require(
            t.max() < END and np.min(np.diff(t.ravel())) > 0, "training cut or overlap"
        )
        y = join(files[key], w.reshape(-1, 5))
        yield key[0], w, y.reshape(-1, 512)


def grouped(idx, keys, a, b, values, nwin):
    """Unweighted signed interaction by complete cells, then groups per parent."""
    ok = a != 0
    key = [d[ok] for d in [idx, *keys]]
    cell = 2 * (a[ok] > 0).astype(int) + (b[ok] > 0)
    if not len(cell):
        return np.empty((0, 2)), np.empty(0, int), 0, 0
    perm = np.lexsort(tuple(reversed(key)))
    change = np.logical_or.reduce([np.diff(d[perm]) != 0 for d in key])
    group = np.cumsum(np.r_[False, change])
    count = int(group[-1]) + 1
    slot = group * 4 + cell[perm]
    num = np.bincount(slot, minlength=count * 4).reshape(count, 4)
    full = num.min(1) > 0
    owners = key[0][perm][np.r_[True, change]][full]
    hits = np.bincount(owners, minlength=nwin)
    used = np.flatnonzero(hits)
    out = []
    for y in values:
        tot = np.bincount(slot, weights=y[ok][perm], minlength=count * 4).reshape(
            count, 4
        )
        m = tot[full] / num[full]
        diff = (m[:, 0] + m[:, 3] - m[:, 1] - m[:, 2]) / 2
        out.append(np.bincount(owners, weights=diff, minlength=nwin)[used] / hits[used])
    return np.column_stack(out), used, int(full.sum()), int(num[full].sum())


def contrasts(w, y):
    t, o, h, l, c = w.transpose(2, 0, 1)
    i, j = np.nonzero((c[:, 145:] != o[:, 145:]) & (o[:, 145:] == c[:, 144:-1]))
    j += 145
    body = c[i, j] - o[i, j]
    upper = h[i, j] - np.maximum(c[i, j], o[i, j])
    lower = np.minimum(c[i, j], o[i, j]) - l[i, j]
    shape = [
        np.abs(body),
        np.where(body > 0, upper, lower),
        np.where(body > 0, lower, upper),
    ]
    close = c[i, j - 1] - c[i, j - 17]
    far = c[i, j - 129] - c[i, j - 145]
    aligned = np.sign(body) * np.sign(close)
    for key, hist, extra in [("far", far, [aligned]), ("near", close, [])]:
        for suffix, time in [("", []), ("_hour", [(t[i, j] // 60) % 24])]:
            v, ix, g, r = grouped(
                i,
                shape + extra + time,
                hist,
                body,
                [y[i, j], y[i, (j + 256) % 512]],
                len(w),
            )
            yield key + suffix, v, t[ix, -1], g, r


def summary(rows):
    val = np.concatenate([r[1] for r in rows])
    times = np.concatenate([r[2] for r in rows])
    prod = np.concatenate([np.full(len(r[1]), r[0]) for r in rows])
    base = dict(
        windows=len(val),
        groups=sum(r[3] for r in rows),
        bar_uses=sum(r[4] for r in rows),
    )
    if len(val) == 0:
        return dict(**base, supported=False, passed=False)
    val = np.column_stack([val, val[:, 0] - val[:, 1]])

    def by(labels, v):
        groups, ids = np.unique(labels, return_inverse=True)
        means = np.zeros((len(groups), v.shape[1]))
        np.add.at(means, ids, v)
        return groups, means / np.bincount(ids)[:, None]

    blocks, x = by(times // BLOCK, val)
    center = x.mean(0)
    draws = np.random.default_rng(2612).integers(len(x), size=(2000, len(x)))
    lo, hi = np.quantile(x[draws].mean(1), [0.025, 0.975], axis=0)
    ps, z = by(prod, val)
    era = [
        by(times[cond] // BLOCK, val[cond])[1][:, 0].mean() if cond.any() else None
        for cond in [times < CUT, times >= CUT]
    ]
    d = np.sign(center[0])
    agree = int((z[:, 0] * d > 0).sum())
    support = len(blocks) >= 16 and len(ps) >= 20 and len(val) >= 1000
    ok = (
        support
        and min(d * edge[k] for edge in (lo, hi) for k in (0, 2)) > 0
        and all(e is not None and e * d > 0 for e in era)
        and 3 * agree >= 2 * len(ps)
    )
    return dict(
        **base,
        blocks=len(blocks),
        products=len(ps),
        mean=center.tolist(),
        ci=np.stack((lo, hi), axis=1).tolist(),
        aligned_products=agree,
        per_product=dict(zip(ps.tolist(), z[:, 0].tolist())),
        era=era,
        supported=support,
        passed=bool(ok),
    )


def screen(wide, tight):
    if not (wide["supported"] and tight["supported"]):
        return "insufficient"
    if wide["passed"] and tight["passed"] and wide["mean"][0] * tight["mean"][0] > 0:
        return "candidate_only"
    return "stop"


def switch(x, left):
    # Signed zeros are controls too. Operate on the raw words, no float arithmetic.
    y = x.copy().view(np.uint32)
    u, v = y[:, ::2], y[:, 1::2]
    target, control = (v, u) if left else (u, v)
    target ^= control[:, np.arange(target.shape[1]) % control.shape[1]] & np.uint32(
        1 << 31
    )
    return y.view(np.float32)


def algebra():
    x = np.random.default_rng(2612).normal(size=(512, 4093)).astype(np.float32)
    x[0, :6] = [
        0.0,
        -0.0,
        np.finfo("f").smallest_subnormal,
        -np.finfo("f").smallest_subnormal,
        np.finfo("f").max,
        -np.finfo("f").max,
    ]
    raw = switch(switch(x, True), False).tobytes()
    y = np.frombuffer(raw, dtype=np.float32).reshape(x.shape)
    restored = switch(switch(y, False), True)
    require(x.tobytes() == restored.tobytes(), "inverse failed")
    quartet = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.float32)
    encoded = switch(quartet, True)
    edge = np.array([[1e-7, 1], [-1e-7, 1]], dtype=np.float32)
    return dict(
        words=x.size,
        exact=True,
        quartet=encoded.tolist(),
        distance_before=float(np.linalg.norm(np.diff(edge, axis=0))),
        distance_after=float(np.linalg.norm(np.diff(switch(edge, True), axis=0))),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    inputs = parser.parse_args().inputs
    require(pa.__version__ == "26.0.1" and np.__version__ == "2.3.3", "dependencies")
    cache = defaultdict(list)
    products = set()
    total = 0
    for j, (p, w, y) in enumerate(panels(inputs), 1):
        total += len(y)
        products.add(p)
        for k, v, t, g, r in contrasts(w, y):
            cache[k].append((p, v, t, g, r))
        if j % 250 == 0:
            print(j, total, file=sys.stderr, flush=True)
    require(total == 39681 and len(products) == 39, "coverage")
    metrics = {k: summary(rows) for k, rows in cache.items()}
    result = dict(
        windows=total,
        products=len(products),
        contracts=j,
        minutes=total * 512,
        columns=["actual", "shift256", "actual_minus_shift256"],
        metrics=metrics,
        decision={k: screen(metrics[k], metrics[k + "_hour"]) for k in ("far", "near")},
        synthetic=algebra(),
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
