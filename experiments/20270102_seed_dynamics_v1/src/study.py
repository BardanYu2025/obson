"""Train-split price arithmetic, no networks."""

from evolve import (
    prepare,
    history,
    table,
    compress,
    expand,
    ages,
    LAGS,
    M,
    split,
    arms,
    address,
)
from pathlib import Path
import sys
import hashlib
import itertools
import numpy as np
from base import ROOT, digest, ensure, read, save, sha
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


def oracle(independent):
    # Complete law, not a random realization. All price moves are -1,0,1.
    m = np.array(list(itertools.product(range(3), repeat=4 if independent else 3)))
    if not independent:
        m = np.column_stack((m, (m[:, 1] - m[:, 0]) % 3))
    moves = m - 1
    c = 100 + moves.cumsum(1)
    o = c - moves
    x = np.stack((o, np.maximum(o, c), np.minimum(o, c), c), axis=-1)
    tape = prepare(x, np.broadcast_to(np.arange(4), o.shape))
    counts = history(tape, "near") * 64
    y = tape.symbols
    data = {}
    for arm in arms():
        if arm.startswith("far"):
            continue
        book = table(counts, split(arm)[1])
        codes = compress(tape, book, arm)
        ensure(np.array_equal(expand(codes, book, arm), x), "synthetic replay")
        addr = address(y, ages(tape.reset)[:, 3], 3, arm)
        s = y[:, 3, 1]
        f = book[1, addr[:, 1], s + 1] - book[1, addr[:, 1], s]
        data[arm] = float(np.log2(M / f).mean())
    return data


def disguised_queue():
    rng = np.random.default_rng(438)
    price = rng.normal(size=2048)
    price[4 * 200 + 1] = 50.0
    a = rng.normal(size=2048)
    a = a / np.linalg.norm(a)
    out = {}
    for prec in (np.float64, np.float32):
        u = a.astype(prec)

        def reflect(x):
            return x - 2 * u * (u @ x)

        h0 = reflect(price.astype(prec))
        h = h0.copy()
        values = []
        for _ in range(512):
            inv = reflect(h)
            values.extend(inv[:4])
            h = reflect(np.roll(inv, -4))
        out[prec.__name__] = dict(
            max_error=float(np.max(np.abs(price - values))),
            max_state_drift=float(np.max(np.abs(h - h0))),
            largest=int(np.argmax(values)),
        )
    return out


def controls():
    yes = oracle(False)
    no = oracle(True)
    queue = disguised_queue()
    ensure(
        yes["near_ordered"] < 0.25
        and yes["near_bag"] > 0.6
        and yes["near_separate"] > 1.55
        and yes["last"] > 1.55,
        "positive control",
    )
    ensure(
        min(no.values()) >= np.log2(3) - 1e-9 and max(no.values()) < 1.62,
        "independent control",
    )
    ensure(
        queue["float64"]["max_error"] < 1e-10
        and all(v["largest"] == 801 for v in queue.values()),
        "queue",
    )
    return dict(ordered_bits=yes, independent_bits=no, disguised=queue)


def batches(rows, n):
    for start in range(0, len(rows), n):
        a = np.stack([v for p, c, i, v in rows[start : start + n]])
        yield a[:, :, 1:], prepare(a[:, :, 1:], a[:, :, 0])


def books(rows):
    counts = {lag: 0 for lag in LAGS}
    for _, tape in batches(rows, 1024):
        for lag in LAGS:
            counts[lag] += history(tape, lag)
    ensure(
        np.array_equal(counts["near"][:, -17:], counts["far"][:, -17:]),
        "common contexts",
    )
    return {a: table(counts[split(a)[0]], split(a)[1]) for a in arms()}


def conditions(rows):
    _, product = np.unique([p for p, c, i, u in rows], return_inverse=True)
    _, time = np.unique([u[-1, 0] // SPAN for p, c, i, u in rows], return_inverse=True)
    n = np.bincount(time)
    eff = float(n.sum() ** 2 / (n @ n))
    m = len(n)
    k = int(product.max() + 1)
    draw = np.random.default_rng(117).integers(0, m, size=(4096, m))
    den = n[draw].sum(1)
    meta = dict(
        windows=len(rows),
        blocks=m,
        effective=eff,
        products=k,
        supported=len(rows) >= 500 and k >= 4 and eff >= 16,
    )

    def compare(vals, cost):
        u = np.bincount(time, weights=vals)
        v = np.bincount(product, weights=vals)
        lo, hi = np.quantile(u[draw].sum(1) / den, [0.025, 0.975])
        good = int((u > 0).sum())
        pos = int((v > 0).sum())
        ok = (
            meta["supported"]
            and lo > 0
            and good * 2 > m
            and pos * 2 > k
            and vals.sum() > max(u.max(), v.max())
        )
        return dict(
            bytes_per_window=float(vals.mean()),
            bits_per_bar=float(vals.mean() / 64),
            positive_windows=int((vals > 0).sum()),
            positive_blocks=good,
            positive_products=pos,
            interval=[float(lo), float(hi)],
            stable=bool(ok),
            net_with_extra_table=int(vals.sum() - cost),
            min_windows_for_extra_table=int(np.ceil(cost / vals.mean()))
            if vals.mean() > 0
            else None,
        )

    return meta, compare


def pairs():
    yield "plain", "activity"
    yield "activity", "last"
    yield "plain", "last"
    for lag in LAGS:
        for suffix in ("ordered", "separate", "bag"):
            yield "last", lag + "_" + suffix
        for suffix in ("bag", "separate"):
            yield lag + "_" + suffix, lag + "_ordered"


def panel(name, rows, ref):
    meta, compare = conditions(rows)
    lengths = {a: [] for a in ref}
    hashes = {a: hashlib.sha256() for a in ref}
    turn = peak = 0
    usable = dict(near=0, far=0)
    for i, (x, tape) in enumerate(batches(rows, 4096)):
        age = ages(tape.reset)
        valid = age[:, 2:] >= 2
        c = x[:, :, 3]
        o, h, low = (x[:, :, k] for k in range(3))
        d = np.sign(np.diff(c, axis=1))
        turn += int(np.count_nonzero(valid & (d[:, 1:] * d[:, :-1] < 0)))
        peak += int(
            np.count_nonzero(
                valid
                & (h[:, 1:-1] > np.maximum(o, c)[:, 1:-1])
                & (h[:, 1:-1] > np.maximum(h[:, 2:], h[:, :-2]))
            )
        )
        for lag, (_, r) in LAGS.items():
            usable[lag] += int(np.sum(age >= r))
        for arm, book in ref.items():
            records = compress(tape, book, arm)
            out = expand(records, book, arm)
            ensure(np.array_equal(out, x), arm + " price mismatch")
            lengths[arm].extend(map(len, records))
            for record in records:
                hashes[arm].update(record)
            print("Verified", name, i, arm, len(lengths[arm]), flush=True)
    sizes = {}
    for arm, seq in lengths.items():
        a = lengths[arm] = np.array(seq)
        ensure(len(a) == len(rows), "all rows")
        sizes[arm] = dict(
            sum=int(a.sum()),
            mean=float(a.mean()),
            median=float(np.median(a)),
            p95=float(np.quantile(a, 0.95)),
            maximum=int(a.max()),
            over_16KiB=int((a > 16384).sum()),
            receipts=hashes[arm].hexdigest(),
        )
    diffs = {
        a + "__" + b: compare(lengths[a] - lengths[b], ref[b].nbytes)
        for a, b in pairs()
    }
    return dict(
        **meta,
        bars=len(rows) * 512,
        turns=turn,
        isolated_highs=peak,
        eligible=usable,
        exact_all=True,
        sizes=sizes,
        paired=diffs,
    )


def study(panels):
    out = dict(controls=controls(), source=len(panels["early"]))
    print("Controls passed, building common counts", out["source"], flush=True)
    b = books(panels["early"])
    out["book"] = {
        a: dict(
            bytes=v.nbytes, sha256=hashlib.sha256(v.astype("<u2").tobytes()).hexdigest()
        )
        for a, v in b.items()
    }
    for name in COUNTS:
        out[name] = panel(name, panels[name], b)
    out["stable"] = {
        key: all(out[k]["paired"][key]["stable"] for k in COUNTS)
        for key in out["later"]["paired"]
    }
    out["joint"] = {
        lag: all(
            out["stable"][a + "__" + lag + "_ordered"]
            for a in ("last", lag + "_separate", lag + "_bag")
        )
        for lag in LAGS
    }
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
