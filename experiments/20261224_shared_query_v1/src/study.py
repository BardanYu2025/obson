"""CPU-only train-partition price arithmetic. No learned neural weights."""

import hashlib
import sys
from pathlib import Path
import numpy as np
from .identity import CFG, ROOT, read, emit, sha, verify
from . import query, fine as precise
from .codec import D, N, NAMES, basis, read as recover, scale, write
from .ask import ask, scored, summary, verdict


def minute(day):
    return int(np.datetime64(day, "m").astype(int))


def windows(runs, tape, period, total):
    ids = []
    symbols = []
    for sym, _, step, part, start, count in runs:
        if step == period and part == "train":
            pos = range(start, start + count - N + 1, N)
            ids.extend(pos)
            symbols.extend([sym] * len(pos))
    ids = np.asarray(ids)
    assert len(ids) == total and (np.diff(ids) >= N).all()
    begin, end = tape[ids, 0], tape[ids + N - 1, 0] + period - 1
    cutoff = minute(CFG["split"])
    assert ((end >= begin) & (end < minute(CFG["limit"]))).all()
    names, prod = np.unique(symbols, return_inverse=True)
    return ids, names, prod, end, end < cutoff, begin >= cutoff


def bars(tape, ids):
    rows = tape[ids[:, None] + np.arange(N)]
    assert (np.diff(rows[:, :, 0], axis=1) > 0).all()
    return rows[:, :, 1:]


def moments(tape, ids):
    scatter = np.zeros((D, D))
    for j in range(0, len(ids), 768):
        x = scale(bars(tape, ids[j : j + 768]))[0]
        scatter += x.T @ x
    return scatter


def stamp(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def blank():
    return dict(mismatches=0, max_unit_error=0.0, direct_leak=0.0, max_normalized=0.0)


def measure(result, z, b, table, q, mode, unit, enhanced):
    new, leak = precise.restore(z, table, q, mode, enhanced)
    err = abs(new - b)
    result["mismatches"] += int((np.rint(new) != b).sum())
    result["max_unit_error"] = max(result["max_unit_error"], float(err.max()))
    result["direct_leak"] = max(result["direct_leak"], leak)
    result["max_normalized"] = max(
        result["max_normalized"], float((err / unit[:, None, None]).max())
    )
    assert np.isfinite(err).all()


def calibrate(tape, ids, groups, table):
    src = []
    for j in range(0, len(ids), 512):
        x, _ = scale(bars(tape, ids[j : j + 512]))
        src.append(x @ table[:56].T)
    return query.fit(table, np.vstack(src), groups)


def encode(x, addr, b, table, q, mode, fine, plain):
    if mode not in ("shared", "motion", "kernel", "diagonal", "fixed"):
        h = write(x, table, mode)
        return h, recover(h, table, mode)
    h, actual, v = query.write(x, table, q, mode)
    if mode in fine:
        z = precise.pack(x, addr, h, actual, v, table)
        unit = addr[:, 2] * 2**24 + addr[:, 3]
        for use, store in [(True, fine), (False, plain)]:
            measure(store[mode], z, b, table, q, mode, unit, use)
        assert np.array_equal(z[:, :32], h)
        h = z[:, :32].copy()
    assert h.nbytes == len(x) * 128
    y, again = query.preview(h, table, q, mode)
    np.testing.assert_allclose(v, again, rtol=0, atol=1e-11)
    assert abs(v.transpose(0, 2, 1) @ v - np.eye(8)).max() < 1e-10
    return h, y


def examples(x, out, pairs, paired, length, pos):
    def describe(i):
        res = []
        for j in pairs[i]:
            row, local = divmod(j, pos.shape[1])
            offset = pos[row, local]
            b = x[row, offset : offset + length]
            low = b[:, 2].min()
            span = b[:, 1].max() - low
            _, addr = scale(x[row : row + 1])
            anchor = addr[0, 0] * 2**24 + addr[0, 1]
            unit = addr[0, 2] * 2**24 + addr[0, 3]

            def series(y):
                return dict(
                    mid=np.round(((y[:, 1] + y[:, 2]) * 0.5 - low) / span, 4).tolist(),
                    h=int(y[:, 1].argmax()),
                    l=int(y[:, 2].argmin()),
                )

            v = dict(truth=series(b), offset=int(offset))
            for k in NAMES[:3]:
                v[k] = series(
                    out[k].reshape(-1, N, 4)[row, offset : offset + length] * unit
                    + anchor
                )
            res.append(v)
        return dict(pair=int(i), items=res)

    if not len(pairs):
        return {}
    d = paired[:, 1] - paired[:, 0]
    refs = dict(first=0)
    for name, cond in [("win", d > 0), ("loss", d < 0)]:
        if cond.any():
            refs[name] = int(cond.argmax())
    return {k: describe(v) for k, v in refs.items()}


def analyze(tape, runs, period, total):
    ids, names, prod, end, prior, later = windows(runs, tape, period, total)
    groups = prod % CFG["folds"]
    times = end[later]
    yr = minute(CFG["year"])
    begin = np.where(times < yr, minute(CFG["split"]), yr)
    slot = (times >= yr) * 100 + (times - begin) // (CFG["group_days"] * 1440)
    early = [ids[prior & (groups == f)] for f in range(4)]
    scatter = [moments(tape, a) for a in early]
    raw = bars(tape, ids[later])
    t, w = scale(raw)
    outputs = {k: np.full_like(t, np.nan) for k in NAMES}
    fine = {k: blank() for k in NAMES[:2]}
    plain = {k: blank() for k in NAMES[:2]}
    init = []
    error = np.zeros((len(t), len(NAMES)))
    for f in range(4):
        tr = prior & (groups != f)
        ev = later & (groups == f)
        assert not np.intersect1d(prod[tr], prod[ev]).size
        table = basis(sum(scatter[j] for j in range(4) if j != f))
        q = calibrate(tape, ids[tr], groups[tr], table)
        sel = np.where(groups[later] == f)[0]
        record = hashlib.sha256()
        for j in range(0, len(sel), 256):
            pick = sel[j : j + 256]
            x = t[pick]
            for i, k in enumerate(NAMES):
                head, y = encode(x, w[pick], raw[pick], table, q, k, fine, plain)
                record.update(head.tobytes())
                outputs[k][pick] = y
                error[pick, i] = ((x - y) ** 2).mean(1)
        init.append(
            dict(
                early=int(tr.sum()),
                mix=q["mix"].tolist(),
                single=q["single"].tolist(),
                coef_gram=q["coef_gram"].tolist(),
                calibration={k: stamp(arr) for k, arr in q.items()},
                late=int(ev.sum()),
                symbols=names[np.unique(prod[ev])].tolist(),
                table=stamp(table),
                visible=record.hexdigest(),
                address=stamp(ids[ev]),
            )
        )
    assert np.isfinite(error).all() and all(
        np.isfinite(a).all() for a in outputs.values()
    )
    before = error[:, NAMES.index("same_count")]
    assert (error[:, NAMES.index("extra_eight")] <= error[:, 0] + 1.0e-10).all()
    mask = before > 0
    assert all(
        (error[:, NAMES.index(k)] <= before + 1e-10).all()
        for k in ("fixed", "motion", "kernel", "shared", "diagonal")
    )
    # Fraction of each window's remaining energy recovered by its next eight entries.
    gains = 1.0 - error[mask] / before[mask, None]
    capture = scored(summary(slot[mask], gains))
    price = scored(summary(slot, error), True)
    price["tail"] = dict(zip(NAMES, np.quantile(error, 0.95, axis=0).tolist()))
    result = dict(
        prior=int(prior.sum()),
        skipped=int((~prior & ~later).sum()),
        n=len(t),
        folds=init,
        fine=fine,
        plain=plain,
        capture=capture,
        price=price,
        questions={},
        n_values=raw.size,
    )
    for length in [CFG["question"], *CFG["additional"]]:
        q, pair, paired, pos = ask(raw, outputs, slot, times, length)
        q["pair_digest"] = stamp(pair)
        q["position_digest"] = stamp(pos)
        result["questions"][str(length)] = q
        if period == CFG["primary"] and length in (64, 128):
            result.setdefault("examples", {})[str(length)] = examples(
                raw, outputs, pair, paired, length, pos
            )
    result["verdict"] = verdict(result)
    return result


def main(src, cmd):
    release = verify()
    for k, r in read(ROOT / "configs/tape.json").items():
        assert (src / k).stat().st_size == r["bytes"] and sha(src / k) == r["sha256"]
    tape = np.memmap(src / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    runs = read(src / "runs.json")
    result = dict(release=release, methods=list(NAMES), periods={})
    for period in CFG["periods"]:
        q = analyze(tape, runs, period, CFG["sources"][str(period)])
        print(period, q["n"], q["questions"]["64"]["pairs"], q["verdict"], flush=True)
        result["periods"][str(period)] = q
    if cmd == "run":
        emit("result.json", result)
    else:
        path = ROOT / "reports/20261224_cpu/result.json"
        assert read(path) == result
        emit("replay.json", dict(release=release, sha256=sha(path), all_equal=True))


if __name__ == "__main__":
    assert sys.argv[2] in ("run", "replay")
    main(Path(sys.argv[1]), sys.argv[2])
