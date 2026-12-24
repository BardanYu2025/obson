"""Product-separated, forward-only arithmetic. There is no network or optimizer."""

from pathlib import Path
import hashlib
import sys
import numpy as np
from .identity import CFG, ROOT, emit, read, sha, verify
from .revise import N, K, L, METHODS, SCORE, preview, reference, evaluate

KEYS = METHODS + ["oracle"]
PAIRS = [
    ("both", "base"),
    ("both", "fixed"),
    ("both", "range"),
    ("both", "tent"),
    ("choose", "range"),
    ("both", "revise"),
    ("revise", "range"),
    ("both", "choose"),
    ("both", "symmetric"),
    ("context", "bag"),
    ("context", "both"),
]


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


def fetch(tape, ids):
    raw = tape[ids[:, None] + np.arange(N)]
    assert (np.diff(raw[:, :, 0], axis=1) > 0).all()
    x = raw[:, :, 1:]
    assert x.min() > 0 and x.max() < 2**40
    o, h, low, c = x.transpose(2, 0, 1)
    assert (np.minimum(o, c) >= low).all() and (np.maximum(o, c) <= h).all()
    return preview(x), c.reshape(len(x), K, L).copy()


def aggregate(loss, groups):
    key, inv, count = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(inv, weights=x) for x in loss.T])
    return key, count, sums


def tabulate(loss, group):
    keys, n, sums = aggregate(loss, group)
    return {
        str(k): dict(n=int(b), means=dict(zip(KEYS, (t / b).tolist())))
        for k, b, t in zip(keys, n, sums)
    }


def statistics(loss, end, symbols, fold):
    slot = (end - minute(CFG["split"])) // (CFG["group_days"] * 1440)
    blocks, count, sums = aggregate(loss, slot)
    eff = float(count.sum()) ** 2 / float(count @ count)
    year = np.where(end < minute(CFG["year"]), 2021, 2022)
    covered = bool(
        eff >= CFG["min_groups"]
        and len(np.unique(year)) == 2
        and len(np.unique(fold)) == CFG["folds"]
    )
    rng = np.random.default_rng(CFG["seed"])
    take = rng.integers(len(count), size=(CFG["draws"], len(count)))
    boot = sums[take].sum(1)
    tail = np.quantile(loss, 0.95, axis=0)
    avg = loss.mean(0)
    assert (boot > 0).all() and (tail > 0).all()
    parts = dict(
        year=tabulate(loss, year),
        fold=tabulate(loss, fold),
        product=tabulate(loss, symbols),
    )
    contrasts = {}
    for a, b in PAIRS:
        i, j = KEYS.index(a), KEYS.index(b)
        reduce = 1.0 - avg[i] / avg[j]
        diff = 1.0 - boot[:, i] / boot[:, j]
        ci = np.quantile(diff, [0.025, 0.975])
        good = {
            k: sum(v["means"][a] < v["means"][b] for v in table.values())
            for k, table in parts.items()
        }
        stable = (
            covered
            and ci[0] > 0
            and good["fold"] == CFG["folds"]
            and good["year"] == 2
            and tail[i] <= tail[j] * (1 + CFG["tail_tolerance"])
        )
        contrasts[a + "_vs_" + b] = dict(
            relative=float(reduce),
            interval=ci.tolist(),
            tail_increase=float(tail[i] / tail[j] - 1),
            positive=good,
            stable=bool(stable),
        )

    def passed(*names):
        return all(contrasts[n]["stable"] for n in names)

    combined = (
        passed("both_vs_base", "both_vs_range", "both_vs_fixed", "both_vs_tent")
        and contrasts["both_vs_range"]["relative"] >= CFG["minimum_gain"]
    )
    decisions = dict(
        supported=covered,
        combined=combined,
        where=combined and passed("choose_vs_range", "both_vs_revise"),
        how=combined and passed("revise_vs_range", "both_vs_choose"),
        local_order=combined and passed("both_vs_symmetric"),
        remote_order=combined
        and passed("context_vs_bag", "context_vs_both")
        and contrasts["context_vs_both"]["relative"] >= CFG["minimum_gain"],
    )
    return dict(
        n=len(loss),
        means=dict(zip(KEYS, avg.tolist())),
        p95=dict(zip(KEYS, tail.tolist())),
        effective=eff,
        blocks=np.column_stack([blocks, count, sums]).tolist(),
        contrasts=contrasts,
        decision=decisions,
        **parts,
    )


def analyze(tape, runs, period, total):
    ids, names, prod, end, prior, later = windows(runs, tape, period, total)
    folds = prod % CFG["folds"]
    loss = np.full((len(ids), len(KEYS)), np.nan)
    addresses = {k: np.full(len(ids), -1) for k in METHODS[1:]}
    metadata = []
    for f in range(CFG["folds"]):
        early = np.where(prior & (folds != f))[0]
        late = np.where(later & (folds == f))[0]
        assert (
            len(early)
            and len(late)
            and not np.intersect1d(prod[early], prod[late]).size
        )
        ref = reference(*fetch(tape, ids[early]))
        metadata.append(
            dict(
                fold=f,
                early=len(early),
                late=len(late),
                products=names[np.unique(prod[late])].tolist(),
                fixed=ref["fixed"],
                site=ref["site"],
                empty=ref["empty"],
            )
        )
        for part in np.array_split(late, 1 + len(late) // 256):
            chart, c = fetch(tape, ids[part])
            val, act = evaluate(chart, c, ref)
            loss[part] = val
            for k in addresses:
                addresses[k][part] = act[k]
    loss = loss[later]
    assert np.isfinite(loss).all()
    addresses = {k: v[later] for k, v in addresses.items()}
    assert all((v >= 0).all() and (v < 12).all() for v in addresses.values())
    counts = {k: np.bincount(v, minlength=12).tolist() for k, v in addresses.items()}
    changed = {
        a + "_vs_" + b: float(np.mean(addresses[a] != addresses[b]))
        for a, b in [
            ("both", "range"),
            ("both", "symmetric"),
            ("context", "bag"),
            ("context", "both"),
        ]
    }
    out = statistics(loss, end[later], names[prod[later]], folds[later])
    return dict(
        reference_windows=int(prior.sum()),
        skipped=int((~(later | prior)).sum()),
        scored_closes=len(SCORE) * K,
        address_counts=counts,
        changed=changed,
        folds=metadata,
        address_sha=hashlib.sha256(ids[later].astype("<i8").tobytes()).hexdigest(),
        **out,
    )


def main(src, mode):
    release = verify()
    for f, r in read(ROOT / "configs/tape.json").items():
        assert (src / f).stat().st_size == r["bytes"] and sha(src / f) == r["sha256"]
    tape = np.memmap(src / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    runs = read(src / "runs.json")
    result = dict(release=release, periods={}, keys=KEYS)
    for k, total in CFG["sources"].items():
        z = analyze(tape, runs, int(k), total)
        result["periods"][k] = z
        print(k, z["n"], z["decision"], z["means"], flush=True)
    if mode == "run":
        emit("result.json", result)
    else:
        assert read(ROOT / "reports/20261224_cpu/result.json") == result
        emit(
            "replay.json",
            dict(
                release=release,
                all_fields_equal=True,
                result_sha=sha(ROOT / "reports/20261224_cpu/result.json"),
            ),
        )


if __name__ == "__main__":
    assert sys.argv[2] in ("run", "replay")
    main(Path(sys.argv[1]), sys.argv[2])
