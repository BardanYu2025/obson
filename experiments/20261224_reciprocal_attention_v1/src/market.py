"""Price arithmetic only. Same dates and questions as the last audit."""

import sys
import hashlib
from pathlib import Path
import numpy as np
from .identity import ROOT, CFG, read, sha, emit, verify

N = 512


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


def stamp(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def order(ohlc):
    # Only score windows with unambiguous order, including ties within an extreme.
    t = np.arange(ohlc.shape[1])
    hi, lo = ohlc[:, :, 1], ohlc[:, :, 2]
    high = hi == hi.max(1, keepdims=True)
    low = lo == lo.min(1, keepdims=True)
    last_h, last_l = (t * high).max(1), (t * low).max(1)
    sign = (last_l < high.argmax(1)).astype(int) - (last_h < low.argmax(1))
    return sign, high, low


def bins(x, slot):
    low = x[:, :, 2].min(1)
    start = x[:, 0, 0]
    w = (x[:, :, 1].max(1) - low).clip(min=1)
    a = (8 * (start - low) // w).clip(0, 7)
    b = (8 * (x[:, -1, 3] - low) // w).clip(0, 7)
    m = np.floor(2 * np.log2(w / start)).astype(int)
    return np.column_stack((slot, a, b, m))


def match(keys, sign, clock):
    # No replacement. Within bins sort by ending time then original window id.
    order = np.argsort(clock, kind="stable")
    groups = {}
    for i in order:
        if sign[i]:
            v = groups.setdefault(tuple(keys[i]), ([], []))
            v[int(sign[i] > 0)].append(i)
    pairs = [(a, b) for lower, r in groups.values() for a, b in zip(lower, r)]
    pair = np.array(pairs, dtype=int).reshape(-1, 2)
    assert np.unique(pair).size == pair.size
    a, b = pair.T
    assert (keys[a] == keys[b]).all() and (sign[a] == -1).all() and (sign[b] == 1).all()
    return pair


def positions(size, length):
    assert length in (64, 128, N)
    if length == N:
        return np.zeros((size, 1), dtype=int)
    phase = np.random.default_rng(CFG["seed"] + length).integers(
        0, length + 1, size=(size, 1)
    )
    return phase + np.arange(N // length - 1)[None, :] * length


def snippets(x, pos, length):
    span = pos[:, :, None] + np.arange(length)
    return x.reshape(-1, N, 4)[np.arange(len(pos))[:, None, None], span].reshape(
        -1, length, 4
    )


# No use of any neural model, synthetic key, price reader or optimizer here.
def ticks(raw):
    anchor = raw[:, 0, 0]
    denom = np.maximum(1, raw[:, :, 1].max(1) - raw[:, :, 2].min(1))
    x = raw.reshape(len(raw), 8, 64, 4)
    h = x[:, :, :, 1]
    low = x[:, :, :, 2]
    idx = np.arange(8) * 64
    z = np.stack(
        [
            (h.max(2) - anchor[:, None]) / denom[:, None],
            (low.min(2) - anchor[:, None]) / denom[:, None],
            h.argmax(2) + idx,
            low.argmin(2) + idx,
        ],
        2,
    ).astype("f4")
    assert z.nbytes == 128 * len(raw)
    return np.frombuffer(z.tobytes(), np.float32).reshape(z.shape)


def locations(z, pos, n):
    # Each 64-bar block offers its first high and first low. Out-of-range witnesses
    # cannot answer a question. Absence on either side counts as failure.
    z = np.repeat(z, pos.shape[1], 0)
    start = pos.reshape(-1, 1)
    out = []
    for k in [0, 1]:
        time = z[:, :, k + 2].astype(int) - start
        v = z[:, :, k] * (1 - 2 * k)
        valid = (time >= 0) & (time < n)
        i = np.where(valid, v, -np.inf).argmax(1)
        t = time[np.arange(len(z)), i]
        out.append(np.where(valid.any(1), t, -1))
    return np.stack(out, 1)


def judged(x, ix, n):
    sign, h, low = order(x)
    times = np.arange(n)
    valid = ix.min(1) >= 0
    ordered = valid & (np.sign(ix[:, 0] - ix[:, 1]) == sign) & (sign != 0)
    dist = np.stack(
        [
            np.where(f, abs(times - ix[:, k, None]), n).min(1)
            for k, f in enumerate([h, low])
        ],
        1,
    )
    joint = ordered & (dist.max(1) <= n // 8)
    return np.stack([valid, ordered, joint, ordered & (dist.max(1) == 0)], 1).astype(
        int
    )


def compare(x, pos, slot, end, z, n, old):
    whole = snippets(x, pos, n)
    groups = np.repeat(slot, pos.shape[1])
    sign = order(whole)[0]
    pairs = match(bins(whole, groups), sign, np.repeat(end, pos.shape[1]))
    assert stamp(pos) == old["position_digest"] and stamp(pairs) == old["pair_digest"]
    ix = locations(z, pos, n)
    ok = judged(whole, ix, n)
    v = ok[pairs].mean(1)
    key, inv, cnt = np.unique(
        groups[pairs[:, 0]], return_inverse=True, return_counts=True
    )
    assert len(pairs) and len(pairs) == old["pairs"]
    rows = np.column_stack([np.bincount(inv, weights=col) for col in v.T])
    earlier = np.asarray(old["paired_joint"]["by_block"])
    assert np.array_equal(earlier[:, :2], np.column_stack([key, cnt]))
    draw = np.random.default_rng(CFG["seed"]).integers(
        len(cnt), size=(CFG["draws"], len(cnt))
    )
    diff = {}
    for j, name in enumerate(["fixed", "shared", "adaptive"]):
        u = rows[:, 2] - earlier[:, j + 2]
        b = u[draw].sum(1) / cnt[draw].sum(1)
        diff[name] = dict(
            mean=float(u.sum() / cnt.sum()), ci=np.quantile(b, [0.025, 0.975]).tolist()
        )
    return dict(
        pairs=len(pairs),
        digest=stamp(pairs),
        paired=v.mean(0).tolist(),
        unpaired_n=int((sign != 0).sum()),
        natural=ok[sign != 0].mean(0).tolist(),
        blocks=np.column_stack([key, cnt, rows]).tolist(),
        diff=diff,
    )


def run(src, cmd):
    release = verify()
    for f, rec in read(ROOT / "configs/tape.json").items():
        assert (src / f).stat().st_size == rec["bytes"] and sha(src / f) == rec[
            "sha256"
        ]
    ref = CFG["prior_result"]
    assert sha(ref["path"]) == ref["sha256"]
    prior = read(ref["path"])
    assert prior["methods"][:3] == ["fixed", "shared", "adaptive"]
    tape = np.memmap(src / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    runs = read(src / "runs.json")
    out = {}
    for period in CFG["periods"]:
        k = str(period)
        old = prior["periods"][k]
        ids, _, prod, end, _, later = windows(runs, tape, period, CFG["sources"][k])
        for j, f in enumerate(old["folds"]):
            assert stamp(ids[later & (prod % 4 == j)]) == f["address"]
        end = end[later]
        yr = minute(CFG["year"])
        begin = np.where(end < yr, minute(CFG["split"]), yr)
        slot = (end >= yr) * 100 + (end - begin) // (CFG["group_days"] * 1440)
        raw = bars(tape, ids[later])
        z = ticks(raw)
        out[k] = dict(n=len(raw), saved=stamp(z), questions={})
        for n in [64, 128, 512]:
            pos = positions(len(raw), n)
            r = compare(raw, pos, slot, end, z, n, old["questions"][str(n)])
            out[k]["questions"][str(n)] = r
        print(period, len(raw), flush=True)
    r = dict(release=release, periods=out, prior=ref["sha256"])
    if cmd == "run":
        emit("market.json", r)
    else:
        f = ROOT / "reports/20261224_cpu/market.json"
        assert cmd == "replay" and read(f) == r
        emit("market-replay.json", dict(release=release, sha=sha(f), replayed=True))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
