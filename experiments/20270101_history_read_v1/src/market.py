"""Frozen arithmetic, no learned model, labels or future. NumPy float64."""

from pathlib import Path
import sys
import numpy as np
from base import ROOT, digest, ensure, read, save, sha
from frames import CUT, forbidden, parent_runs

SPAN = 28 * 1440
EPS = 1e-6
BATCH = 128
ARMS = ("direct", "equal", "soft", "fixed", "signed")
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


def residual(z):
    # [B, 256, 4] -> 64 strips, 3 positions per column after the known bar
    t = z.reshape(len(z), 64, 4, 4)
    return t[:, :, 1:, :] - t[:, :, 0:1, 3:4]


def history_gram(prefix):
    x = residual(prefix).transpose(0, 2, 1, 3).reshape(len(prefix), 3, 256)
    c = x @ x.swapaxes(1, 2)
    tr = c.trace(axis1=1, axis2=2)
    return np.where(
        tr[:, None, None] > 0, c / np.where(tr > 0, tr, 1)[:, None, None], np.eye(3) / 3
    )


def axes(c):
    val, v = np.linalg.eigh(c)
    ensure((val[:, 0] > 0).all(), "singular reference moment")
    return v[:, :, ::-1].transpose(0, 2, 1)


def reference(rows):
    rows = sorted(rows, key=lambda r: r[3][-1, 0])
    g = np.concatenate(
        [
            history_gram(logbars(rows[i : i + BATCH])[:, :256])
            for i in range(0, len(rows), BATCH)
        ]
    )
    base = g.mean(0)
    # Common expansion menu. Seven equal-size chronological calibration bins.
    extra = axes(np.stack([x.mean(0) for x in np.array_split(g, 7)]))[:, 0]
    return base, extra


def tree(p):
    # Split 1 | 2,3, then 2 | 3. The common prefix alone determines p.
    a = p / p.sum(1, keepdims=True)
    tail = a[:, 1:].sum(1, keepdims=True)
    b = np.divide(a[:, 1:], tail, out=np.full_like(a[:, 1:], 0.5), where=tail > 0)
    return np.stack(
        [
            a,
            np.column_stack([np.ones(len(a)), -b]),
            np.broadcast_to([0.0, 1.0, -1.0], a.shape),
        ],
        1,
    )


def menu(name, c, base, extra):
    shape = c.shape
    if name == "direct":
        w = np.broadcast_to(np.eye(3), shape)
    elif name == "equal":
        w = tree(np.ones_like(c[:, 0]))
    elif name == "fixed":
        w = np.broadcast_to(axes(base[None]), shape)
    elif name == "soft":
        w = tree(np.abs(axes(c)[:, 0]))
    elif name == "signed":
        w = axes(c)
    else:
        raise ValueError(name)
    if extra is not None:
        w = np.concatenate((w, np.broadcast_to(extra, (len(c), 7, 3))), 1)
    return w / np.linalg.norm(w, axis=2, keepdims=True)


def select(w, c):
    # Same dynamics for all. Header determines addresses before payload is read.
    # Maximal next predicted reduction under the common moment and linear decoder.
    r = c.copy()
    selected = []
    batch = np.arange(len(c))
    for _ in (1, 2):
        wc = w @ r
        divisor = (wc * w).sum(-1)
        ok = divisor > EPS**2
        gain = np.divide(
            (wc * wc).sum(-1), divisor, where=ok, out=np.full_like(divisor, -np.inf)
        )
        idx = gain.argmax(1)
        ensure(ok[batch, idx].all(), "positive innovation")
        selected.append(idx)
        u = wc[batch, idx]
        r = r - u[:, :, None] * u[:, None, :] / divisor[batch, idx, None, None]
    first = w[batch, selected[0]]
    second = w[batch, selected[1]]
    vol = np.abs((np.cross(first, second)[:, None, :] * w).sum(-1))
    last = vol.argmax(1)
    ensure((vol[batch, last] > EPS**2).all(), "dependent rows")
    return np.column_stack([*selected, last])


def recover(w, c, b):
    # Decoder sees selected directions W, selected measurements b and C only.
    if w.shape[1] == 3:
        return np.linalg.solve(w, b)
    wc = w @ c
    return wc.transpose(0, 2, 1) @ np.linalg.solve(wc @ w.transpose(0, 2, 1), b)


def codes(x):
    return x.transpose(0, 2, 1, 3).reshape(len(x), 3, 256)


def decode(b):
    return b.reshape(len(b), 3, 64, 4).transpose(0, 2, 1, 3)


def peaks(y):
    c = y[:, :, 3]
    d = np.diff(c, axis=1)
    return np.where(
        (d[:, :-1] > 1e-9) & (d[:, 1:] < -1e-9),
        1,
        np.where((d[:, :-1] < -1e-9) & (d[:, 1:] > 1e-9), -1, 0),
    )


def metrics(actual, guess):
    d = guess - actual
    t, z = peaks(actual), peaks(guess)
    edges = np.abs(np.diff(actual[:, :, 3], axis=1))
    prom = np.minimum(edges[:, :-1], edges[:, 1:]) * (t != 0)
    best = prom.argmax(1)
    b = np.arange(len(t))
    event = t[b, best] != 0
    inside = (best + 1) % 4 != 0
    hit = (t[b, best] == z[b, best]) & event
    o, h, low, cl = guess.transpose(2, 0, 1)
    return dict(
        sse=(d * d).sum((1, 2)),
        rare_n=event.astype(int),
        rare_hit=hit.astype(int),
        unknown_n=(event & inside).astype(int),
        unknown_hit=(hit & inside).astype(int),
        false=((t != z) & (z != 0)).sum(1),
        turns=(t != 0).sum(1),
        hits=((t == z) & (t != 0)).sum(1),
        invalid=((np.maximum(o, cl) > h + 1e-9) | (np.minimum(o, cl) < low - 1e-9)).sum(
            1
        ),
    )


def gradient(c0, g, x):
    # d/dt of D_dynamic - D_fixed at 0. Same estimated moment C(t) for both readers.
    val, u = np.linalg.eigh(c0)
    high = u[:, -1]
    low = u[:, :2]
    ensure(val[-1] - val[-2] > EPS, "leading gap")
    delta = low.T @ (g - c0) @ high
    t = x @ x.swapaxes(1, 2)
    return (
        -2 * delta * (low.T @ t @ high) * (1 / (val[-1] - val[:2]) - 1 / val[-1])
    ).sum(1)


def batch_stats(q, base, extra):
    early, late = q[:, :256], q[:, 256:]
    g = history_gram(early)
    c = (g + base) / 2
    x = codes(residual(late))
    out = {"derivative": gradient(base, g, x), "energy": (x * x).sum((1, 2))}
    for count, dup in ((3, None), (10, extra)):
        for name in ARMS:
            w = menu(name, c, base, dup)
            payload = w @ x
            addr = select(w, c)
            ar = np.arange(len(q))[:, None]
            for k in (1, 2, 3):
                ix = addr[:, :k]
                result = recover(w[ar, ix], c, payload[ar, ix])
                err = np.abs(result - x).max((1, 2))
                if k == 3:
                    ensure((err < EPS).all(), "full price recovery")
                    out[f"{count}/{name}/3/max"] = err
                    continue
                anchor = late[:, ::4, :]
                guess = np.concatenate(
                    (anchor[:, :, None, :], decode(result) + anchor[:, :, None, 3:4]), 2
                ).reshape(len(q), 256, 4)
                for key, y in metrics(late, guess).items():
                    out[f"{count}/{name}/{k}/{key}"] = y
    return out


def aggregate(rows, base, extra):
    chunks = [
        batch_stats(logbars(rows[i : i + BATCH]), base, extra)
        for i in range(0, len(rows), BATCH)
    ]
    xs = {f: np.concatenate([y[f] for y in chunks]) for f in chunks[0]}
    blocks = np.array([r[-1][-1, 0] // SPAN for r in rows])
    products = np.array([r[0] for r in rows])
    groups = {
        k: [v == i for i in np.unique(v)]
        for k, v in (("blocks", blocks), ("products", products))
    }

    def compare(a, b):
        d = a - b
        return dict(
            mean=float(d.mean()),
            win={
                k: int(sum(d[idx].mean() < 0 for idx in masks))
                for k, masks in groups.items()
            },
        )

    result = dict(
        n=len(rows),
        addresses=digest([[p, c, i] for p, c, i, u in rows]),
        counts={k: len(v) for k, v in groups.items()},
        gradient=compare(xs["derivative"], 0.0),
        energy=float(xs["energy"].mean()),
        max_full=max(float(v.max()) for k, v in xs.items() if k.endswith("/max")),
        tables={},
        paired={},
    )
    for count in (3, 10):
        for k in (1, 2):
            for name in ARMS:
                key = f"{count}/{name}/{k}/"
                result["tables"][key[:-1]] = {
                    n[len(key) :]: float(v.mean())
                    if n.endswith("/sse")
                    else int(v.sum())
                    for n, v in xs.items()
                    if n.startswith(key)
                }
                result["paired"][key[:-1]] = compare(
                    xs[f"{count}/signed/{k}/sse"], xs[key + "sse"]
                )
    return result


def main(folder, pack, target):
    for f, expected in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == expected, f)
    panels = collect(folder, pack)
    base, extra = reference(panels["early"])
    out = dict(
        release=sha(ROOT / "release.json"),
        early=len(panels["early"]),
        early_hash=digest([[p, c, i] for p, c, i, u in panels["early"]]),
        base=base.tolist(),
        extra=extra.tolist(),
    )
    for k, n in COUNTS.items():
        out[k] = aggregate(panels[k], base, extra)
        print(k, n, out[k]["max_full"], flush=True)
    save(target, out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
