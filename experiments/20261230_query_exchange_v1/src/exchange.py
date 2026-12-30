"""What survives a permutation of winners preserving their exact frequency?"""

from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from address import quotes
from base import ROOT, read, verify, ensure, sha, quiet, save
from units import layout, view
from interior import prepare, measure

PRIMARY = ("price", "873-A", "873-A-init", "874-A", "874-A-init")


def load(p):
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def read_panel(market, folder):
    manifest = read(ROOT / "configs/inputs.json")
    path = market / "bars.i8"
    for f, s in [(path, manifest["tape"])] + [
        (folder / k, v) for k, v in manifest["files"].items()
    ]:
        ensure(f.stat().st_size == s["bytes"] and sha(f) == s["sha256"], str(f))
    tape = np.memmap(path, mode="r", dtype="<i8").reshape(-1, 5)
    idx = SimpleNamespace(**load(folder / "addresses.npz"))
    idx.m = len(idx.history)
    z = load(folder / "supplement.npz")
    idx.q = z["main_query"]
    ensure((idx.m, len(idx.q)) == (23004, 12093), "panel counts")
    np.testing.assert_array_equal(idx.q, np.arange(idx.m, len(idx.offsets)))
    np.testing.assert_array_equal(z["main_library"], np.arange(idx.m))
    ensure(idx.offsets.min() >= 0 and idx.offsets.max() + 511 < len(tape), "offset")
    ensure(
        tape[idx.offsets[: idx.m] + 511, 0].max() < tape[idx.offsets[idx.m :], 0].min(),
        "time",
    )
    methods = read(folder / "supplement.json")["methods"]
    ensure(
        tuple(methods[:5]) == PRIMARY and len(set(methods)) == len(methods) == 13,
        "method order",
    )
    winners = {}
    for k, name in enumerate(methods):
        ids = z["main_selected"][:, k, 0]
        if name in PRIMARY:
            np.testing.assert_array_equal(
                load(folder / name / "rank.npz")["top"][:, 0], ids
            )
        ensure(((ids >= 0) & (ids < idx.m)).all(), "unavailable")
        ensure((idx.products[ids] != idx.products[idx.q]).all(), "product")
        winners[name] = ids
    return (
        tape,
        idx,
        winners,
        z["main_by_query"][:, :, 0, :],
        load(folder / "checks.npz")["complex"],
    )


def amplitude(a):
    widths = layout()
    answer = np.zeros(len(a))
    for i, side in enumerate((a[:, :168], a[:, -168:])):
        groups, _, _ = view(side, widths[i])
        for group in groups:
            for f in group:
                answer += np.mean(f * f, axis=(1, 2)) / 3
    return answer


def panel_features(tape, idx):
    parts = [np.empty((len(idx.offsets), 512 // s)) for s in (8, 32, 128)]
    scene = []
    energy = []
    for j in range(0, len(idx.offsets), 256):
        sl = slice(j, j + 256)
        v = quotes(tape, idx.offsets[sl])
        scene.append(quiet(v))
        energy.append(amplitude(v))
        for s, p in zip((8, 32, 128), parts, strict=True):
            y = np.sign(v[:, s - 1 :: s, 3] - v[:, ::s, 0])
            p[sl] = (y - y.mean(1, keepdims=True)) / np.sqrt(2 * y.shape[1])
    return (
        prepare(tape, idx, parts),
        np.concatenate(scene)[idx.m :],
        np.concatenate(energy)[: idx.m],
    )


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def exchange(x, y, groups):
    # Center within product and time blocks, with one row per query including repeats.
    ensure(len(x) > 0 and x.shape == y.shape and len(y) == len(groups), "pair shapes")
    _, g, c = np.unique(groups, return_inverse=True, return_counts=True)

    def center(a):
        mean = np.zeros((len(c), a.shape[1]))
        np.add.at(mean, g, a)
        return (mean / c[:, None])[g]

    mx, my = center(x), center(y)
    real = dot(x, y)
    null = dot(x, my)
    dx = x - mx
    dy = y - my
    excess = dot(dx, dy)
    # Per-query allocations need not agree, but the two decompositions agree per group.
    np.testing.assert_allclose(
        np.bincount(g, weights=real - null),
        np.bincount(g, weights=excess),
        atol=1e-12,
        rtol=1e-12,
    )
    a, b = np.sqrt(dot(dx, dx).mean()), np.sqrt(dot(dy, dy).mean())
    return 100 * excess, dict(
        real=float(100 * real.mean()),
        shuffled=float(100 * null.mean()),
        paired=float(100 * excess.mean()),
        query_rms=float(a),
        winner_rms=float(b),
        alignment=float(excess.mean() / (a * b)) if a * b > 0 else None,
    )


def percentile(values, target):
    v = np.sort(values)
    return (
        50
        * (
            np.searchsorted(v, target, side="left")
            + np.searchsorted(v, target, side="right")
        )
        / len(v)
    )


def exposure(products, query, win, energy):
    # Reweight by times this record could have been selected, not by times it was scored.
    possible = np.full(len(products), len(query), dtype=np.int64)
    rank = np.empty(len(query))
    own = np.empty(len(query))
    for p in np.unique(products):
        mask = products == p
        q = query == p
        possible[mask] -= q.sum()
        w = mask[win]
        own[w] = percentile(energy[mask], energy[win[w]])
    for p in np.unique(query):
        m = query == p
        rank[m] = percentile(energy[products != p], energy[win[m]])
    counts = np.bincount(win, minlength=len(products))
    ensure(np.all(counts <= possible), "selection count")
    return rank, dict(
        unique=int(np.count_nonzero(counts)),
        maximum=int(counts.max()),
        count_histogram={
            str(k): int(v) for k, v in enumerate(np.bincount(counts)) if v
        },
        effective=float(len(query) ** 2 / (counts @ counts)),
        max_per_10000_opportunities=float(
            10000 * np.max(counts / np.maximum(possible, 1))
        ),
        legal_percentile=float(rank.mean()),
        candidate_product_percentile=float(own.mean()),
    )


def band(diffs, blocks):
    _, g = np.unique(blocks, return_inverse=True)
    n = np.bincount(g)
    sums = np.stack([np.bincount(g, weights=x) for x in diffs.values()], axis=1)
    w = np.random.default_rng(21201).multinomial(
        len(n), np.full(len(n), 1 / len(n)), 12000
    )
    t = 0.025 / 28
    lo, hi = np.quantile((w @ sums) / (w @ n)[:, None], [t, 1 - t], axis=0)
    eff = float(len(g) ** 2 / (n @ n))

    def classify(a, b):
        return "open" if eff < 16 else "up" if a > 0 else "down" if b < 0 else "open"

    return dict(
        blocks=len(n),
        effective=eff,
        contrasts={
            k: dict(
                mean=float(v.mean()), low=float(a), high=float(b), status=classify(a, b)
            )
            for (k, v), a, b in zip(diffs.items(), lo, hi, strict=True)
        },
    )


def examine(idx, winners, values, energy, sel):
    q = idx.q[sel]
    prod = idx.products[q]
    blocks = idx.blocks[sel]
    _, g = np.unique(
        np.column_stack([np.unique(prod, return_inverse=True)[1], blocks]),
        axis=0,
        return_inverse=True,
    )
    n = np.bincount(g)
    results = {}
    net = {}
    for name, all_ids in winners.items():
        ids = all_ids[sel]
        rank, desc = exposure(idx.products[: idx.m], prod, ids, energy)
        net[name] = {"rank": rank}
        for k, v in values.items():
            net[name][k], desc[k] = exchange(v[q], v[ids], g)
        results[name] = desc
    diff = {}
    for name in ("873-A", "874-A"):
        for k in values:
            actual = net[name][k]
            diff[f"{name}/{k}/reassign"] = actual
            diff[f"{name}/{k}/init"] = actual - net[name + "-init"][k]
            diff[f"{name}/{k}/price"] = actual - net["price"][k]
        diff[f"{name}/rank/init"] = net[name]["rank"] - net[name + "-init"]["rank"]
    ensure(len(diff) == 14, "contrast family")
    return dict(
        n=len(q),
        products=len(np.unique(prod)),
        groups=len(n),
        singleton=int((n == 1).sum()),
        ordered_distinct_pairs=int(n @ (n - 1)),
        methods=results,
        **band(diff, blocks),
    )


def run(market, folder):
    release = verify()
    tape, idx, winners, base, prior_scene = read_panel(market, folder)
    v, scene, energy = panel_features(tape, idx)
    np.testing.assert_array_equal(scene, prior_scene)
    ensure(scene.dtype == bool and scene.sum() == 2969, "complex")
    recalculated = measure(v, idx.q, np.column_stack(list(winners.values())))
    np.testing.assert_allclose(recalculated, base, rtol=0, atol=1e-12)
    vals = {"order": np.column_stack(v[:3]) / np.sqrt(3), "turns": v[-1]}
    return dict(
        release=release,
        maximum_discrepancy=float(np.abs(base - recalculated).max()),
        all=examine(idx, winners, vals, energy, np.ones(len(scene), bool)),
        complex=examine(idx, winners, vals, energy, scene),
    )


if __name__ == "__main__":
    market, folder, out = map(Path, sys.argv[1:])
    save(out, run(market, folder))
