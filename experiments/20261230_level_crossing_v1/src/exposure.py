"""Audit an observable calendar of actual price-level encounters, without running weights."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from calculation import (
    ROOT,
    digest,
    ensure,
    norm,
    observations,
    quiet,
    read,
    save,
    score,
    sha,
    verify,
)

SIMPLE = (
    "ohlc",
    "close",
    "means",
    "width",
    "square",
    "levels",
    "unsigned",
    "direction",
    "net",
    "outer",
    "teacher",
)
CONTROLS = SIMPLE + (
    "pooled_early",
    "pooled_late",
    "own",
    "early_only",
    "late_only",
    "empty",
    "swap",
)
TESTS = ("touch", "back")
SOURCES = ("cross", "bag")
LAGS = (1, 4, 16)
BLOCK = 28 * 1440


def rank(history, price):
    # history [B,i,s], price [B,j,t] -> [B,i,j,t]. Each tie contributes half.
    a = price[:, None, :, :, None]
    b = history[:, :, None, None, :]
    return ((a > b).sum(-1) + 0.5 * (a == b).sum(-1)) / history.shape[2]


def crossings(r, lag):
    return np.abs(r[..., lag:] - r[..., :-lag]).mean(-1)


def returns(r, lag):
    a, b, c = r[..., : -2 * lag], r[..., lag:-lag], r[..., 2 * lag :]
    return (np.abs(b - a) + np.abs(c - b) - np.abs(c - a)).mean(-1) / 2


def exchange(r):
    n = r.shape[-1]
    return (
        2 * (np.sort(r, axis=-1) * (2 * np.arange(n) - n + 1)).sum(-1) / (n * (n - 1))
    )


def touch(history, h, lo):
    a = history[:, :, None, None, :]
    return ((h[:, None, :, :, None] >= a) & (lo[:, None, :, :, None] <= a)).mean(
        (-1, -2)
    )


def profile(q):
    return norm(np.sqrt(np.maximum(q, 0)).reshape(len(q), -1))


def flow(h, z):
    r = rank(h, z)
    return np.mean([crossings(r, lag) for lag in LAGS], axis=0), exchange(r)


def job(x):
    def phase(y):
        return np.split(y.reshape(len(y), 8, 32), 2, axis=1)

    _, h, lo, c = x.transpose(2, 0, 1)
    old, now = phase((h + lo)[:, ::2])
    early, late = phase(c[:, 1::2])
    r = rank(early, late)
    hit = touch(early, phase(h[:, 1::2])[1], phase(lo[:, 1::2])[1])
    ret = np.mean([returns(r, k) for k in (2, 8)], 0)
    a, b = flow(old, now)
    own, _ = flow(now, now)
    early_only, _ = flow(old, old)

    def tmp(z):
        return profile(
            np.stack([np.ptp(z, axis=2), np.abs(np.diff(z, axis=2)).mean(-1)], axis=1)
        )

    out = {k: v for k, v in observations(x).items() if k in SIMPLE}
    out.update(
        cross=profile(a),
        bag=profile(b),
        touch=profile(hit),
        back=profile(ret),
        pooled_early=profile(a.mean(1)),
        pooled_late=profile(a.mean(2)),
        own=profile(own),
        early_only=profile(early_only),
        late_only=tmp(now),
        empty=(a.sum((1, 2)) == 0).astype("f8")[:, None],
        changed=profile(np.roll(a, 2, axis=1)),
    )
    return out


def project(x):
    a = x - x.mean(0)
    eig, u = np.linalg.eigh(a.T @ a)
    return u[:, -4:], float(eig[-4:].sum() / eig.sum())


def analyze(chunks, basis):
    rows = defaultdict(list)
    low = []
    for x in chunks:
        low.extend(quiet(x))
        for k, v in job(x).items():
            rows[k].append(v)
    rows = {k: np.concatenate(items) for k, items in rows.items()}
    var = None
    if basis is None:
        basis, var = project(rows["cross"])
    y = {k: score(v) for k, v in rows.items()}
    y["swap"] = score(rows["cross"], rows["changed"])
    y["rank4"] = score(rows["cross"] @ basis)
    empty = {
        k: np.linalg.norm(rows[k], axis=1).reshape(-1, 6) == 0
        for k in (*SOURCES, *TESTS)
    }
    return y, np.array(low).reshape(-1, 6).sum(1) >= 3, basis, var, empty


def verdict(y, mask, dates, seed, empty):
    a = {k: v[mask] for k, v in y.items()}
    n = int(mask.sum())
    _, ii, count = np.unique(dates[mask], return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(count), np.full(len(count), 1 / len(count)), size=40000)
    names = (*SOURCES, "rank4", *CONTROLS)
    neg = int((np.prod(a["cross"], axis=1) < 0).sum())
    result = dict(
        groups=n,
        negative=neg,
        zero={k: float(v[mask].mean()) for k, v in empty.items()},
        blocks=len(count),
        effective=float(n**2 / (count @ count)),
        test={},
    )
    acceptable = neg >= 0.1 * n and result["effective"] >= 12
    cap = True
    ordered = True
    for t in ("cross", *TESTS):
        v = np.stack([0.5 + 0.5 * a[k] * a[t] for k in names], axis=2)
        by = np.zeros((len(count), len(names)))
        np.add.at(by, ii, v.mean(1))
        boot = (w @ by) / (w @ count)[:, None]
        ave = v.mean((0, 1))
        worse = boot[:, 3:].max(1)
        low = np.quantile(
            np.column_stack(
                (
                    boot[:, 0] - 0.5,
                    boot[:, 0] - worse,
                    boot[:, 0] - boot[:, 1],
                    boot[:, 2] - worse,
                )
            ),
            0.05 / 48,
            axis=0,
        )
        conflict = a["cross"] * a["bag"] < 0
        # Preserve all ties and all groups in the main test. Same-bar shuffle is a secondary control.
        result["test"][t] = dict(
            rates=dict(zip(names, ave.tolist())),
            lower=low.tolist(),
            ties=float((a[t] == 0).mean()),
            complete=dict(zip(names, (v == 1).all(1).mean(0).tolist())),
            disagreements=int(conflict.sum()),
            when_disagree=float(v[:, :, 0][conflict].mean())
            if conflict.any()
            else None,
        )
        if t == "cross":
            cap = bool(ave[2] >= 0.70)
        else:
            acceptable = acceptable and bool(
                ave[0] >= 0.60
                and ave[0] >= ave[3:].max() + 0.05
                and np.all(low[:2] > 0)
            )
            cap = cap and bool(
                ave[2] >= 0.55 and ave[2] >= ave[3:].max() + 0.02 and low[3] > 0
            )
            if t == "back":
                ordered = bool(ave[0] - ave[1] >= 0.02 and low[2] > 0)
    result.update(phase=bool(acceptable), capacity=bool(cap), ordered=ordered)
    return result


def walks():
    rng = np.random.default_rng(20290)
    for _ in range(32):
        step = rng.integers(-3, 4, size=(192, 512))
        c = 20000 + np.cumsum(step, axis=1)
        o = c - step
        yield np.stack(
            (
                o,
                np.maximum(c, o) + rng.integers(0, 3, c.shape),
                np.minimum(c, o) - rng.integers(0, 3, c.shape),
                c,
            ),
            axis=-1,
        )


def run(market, pack, out):
    ensure(np.__version__ == "2.3.3", "numpy")
    release = verify()
    for k, v in read(ROOT / "configs/groups.json")["files"].items():
        ensure(sha(pack / k) == v, "address " + k)
    ensure(
        sha(market / "bars.i8")
        == read(ROOT / "configs/tape.json")["files"]["bars.i8"]["sha256"],
        "tape",
    )
    tape = np.memmap(market / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    old = read(pack / "screen.json")
    out.mkdir(exist_ok=False, parents=True)
    panels = {}
    sources = {}
    basis = None
    addresses = set()

    def flatten(groups):
        return [x for g in groups for pair in g for x in pair]

    addresses.update(r[2] for r in flatten(read(pack / "review-source.json")))
    for j, key in enumerate(("write", "read", "transfer")):
        groups = read(pack / (key + ".json"))
        ensure(digest(groups) == old["sources"][key]["groups"], "group")
        idx = np.array([r[2] for r in flatten(groups)])
        ensure(len(set(idx)) == len(idx) and not addresses.intersection(idx), "reuse")
        addresses.update(idx)
        dates = np.array([g[0][0][-1] // BLOCK for g in groups])
        chunks = (
            tape[idx[i : i + 192, None] + np.arange(512), 1:]
            for i in range(0, len(idx), 192)
        )
        y, stress, basis, var, empty = analyze(chunks, basis)
        if key == "write":
            fraction = var
            save(out / "basis.json", basis.tolist())
        for label, mask in ((key, np.ones(len(groups), bool)), ("quiet", stress)):
            if label == "quiet" and key != "read":
                continue
            ensure(mask.sum() == old["panels"][label]["groups"], "subset")
            panels[label] = verdict(
                y, mask, dates, 20203 if label == "quiet" else 20200 + j, empty
            )
        save(out / f"{key}.json", {k: v.tolist() for k, v in y.items()})
        sources[key] = sha(out / f"{key}.json")
    ny, _, _, _, _ = analyze(walks(), basis)
    nulls = {
        t: {
            k: float(0.5 + 0.5 * (ny[k] * ny[t]).mean())
            for k in (*SOURCES, "rank4", *CONTROLS)
        }
        for t in TESTS
    }
    ok = {
        k: all(panels[p][k] for p in ("read", "transfer", "quiet"))
        for k in ("phase", "capacity", "ordered")
    }
    result = dict(
        release=release,
        panels=panels,
        sources=sources,
        variance=fraction,
        walk=nulls,
        gates=ok,
        gpu_phase=ok["phase"] and ok["capacity"],
        gpu_order=all(ok.values()),
        weights=False,
    )
    save(out / "outcome.json", result)
    print(ok)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
