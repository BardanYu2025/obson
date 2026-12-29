"""Address-only and training-era preparation. Never use a development response to choose a donor."""

import hashlib
from dataclasses import dataclass
import numpy as np

from .data import Panel
from .identity import ROOT, read, digest
from .switches import SPANS, BATCH, design, features, intervention, support


def name(n, side):
    return str(n) + ("H" if side == 1 else "L")


@dataclass
class Pairing:
    span: int
    side: int
    idx: np.ndarray  # paired order, switches first, then separated controls
    loc: np.ndarray
    product: np.ndarray
    blocks: np.ndarray
    tick: np.ndarray
    exposure: np.ndarray
    stats: dict

    @property
    def count(self):
        return len(self.idx) // 2

    def inputs(self, tape, ids):
        q = tape[self.idx[ids, None] + np.arange(512), 1:]
        loc = self.loc[ids]
        return (
            np.stack(
                [
                    intervention(q, loc, self.side, i, j, True)
                    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))
                ]
            ).astype("f8")
            / 1e4
        )


def nearest(v, p, want, pool):
    """Within product. Greedy pairs then minimise both within-pair distance and total covariate imbalance, without replacement."""
    v = (v - v[want].mean(0)) / np.maximum(v[want].std(0), 1e-8)
    used = np.zeros(len(p), bool)
    lhs = []
    rhs = []
    # Fixed switch order by address, independent of model and candidate outcomes.
    for i in np.flatnonzero(want):
        candidates = np.flatnonzero(pool & (p == p[i]) & ~used)
        if not len(candidates):
            continue
        d = (v[candidates] - v[i]) ** 2
        j = candidates[d.sum(1).argmin()]
        used[j] = True
        lhs.append(i)
        rhs.append(j)
    # Objective = sum of squared paired differences + squared norm of the sum.
    total = (v[lhs] - v[rhs]).sum(0)
    for _ in range(10):
        moved = False
        for k, i in enumerate(lhs):
            old = rhs[k]
            candidates = np.flatnonzero(pool & (p == p[i]) & ~used)
            if not len(candidates):
                continue
            trial = v[i] - v[candidates]
            prior = v[i] - v[old]
            rest = total - prior
            cost = (trial**2 + (rest + trial) ** 2).sum(1)
            j = cost.argmin()
            if cost[j] + 1e-10 < prior @ prior + total @ total:
                new = candidates[j]
                used[new], used[old] = True, False
                rhs[k] = new
                total = rest + trial[j]
                moved = True
        if not moved:
            break
    return np.array(lhs + rhs, dtype="i8")


def pair(panel, phase, n, side, ref):
    rows = panel.rows[phase]
    starts = np.array([t[2] for t in rows])
    groups = []
    for start in range(0, len(rows), BATCH):
        ix = starts[start : start + BATCH]
        q = panel.tape[ix[:, None] + np.arange(512), 1:]
        ok, loc, m = design(q, n, side)
        if not ok.any():
            continue
        q = q[ok]
        scale = features(q)[0]
        same = np.ones(len(q), bool)
        for i, j in ((0, 1), (1, 0), (1, 1)):
            same &= features(intervention(q, loc, side, i, j, True))[0] == scale
        # Edit magnitude in the network's units, target and donor positions, scale.
        price = q[np.arange(len(q))[:, None], loc, 1 if side == 1 else 2]
        dose = 1e4 * side * np.log(price[:, 1::2] / price[:, ::2]) / scale[:, None]
        assert (dose > 0).all()
        pos = loc / [8, n // 2, 8, n // 2]
        cost = np.column_stack([np.log2(dose), pos, np.log2(scale)])
        table = np.column_stack([ix[ok], loc, same, *m.values()]).astype("<i8")
        groups.append((table, cost, (start + np.flatnonzero(ok))))
    raw, v, ix = [np.concatenate(t) for t in zip(*groups, strict=True)]
    if hashlib.sha256(raw.tobytes()).hexdigest() != ref["identity"]:
        raise ValueError("Eligibility differs from arithmetic screen")
    ids = raw[:, 0]
    product = np.asarray([rows[i][0] for i in ix])
    end = panel.tape[ids + 511, 0]
    tick = np.array([panel.ticks.get(rows[i][1], 0) for i in ix], dtype=float)
    keep = raw[:, 5].astype(bool)
    # Frozen offsets avoid platform-dependent matches at near-ties.
    manifest = read(ROOT / "configs/matches.json")
    offsets = np.asarray(
        manifest[name(n, side)][{"write": 0, "read": 1}[phase]], dtype="i8"
    )
    if not np.all(np.diff(ids) > 0):
        raise ValueError("unsorted tape")
    chosen = np.searchsorted(ids, offsets)
    if (chosen >= len(ids)).any() or not np.array_equal(ids[chosen], offsets):
        raise ValueError("locked candidate missing")
    a, b = np.split(chosen, 2)
    if not (
        keep[chosen].all()
        and (raw[a, 6] == 1).all()
        and (raw[b, 7] == 1).all()
        and len(a) == ref["switch"]["n"]
    ):
        raise ValueError("invalid or incomplete matches")
    if len(a) == 0:
        raise ValueError("no pairs")
    assert np.unique(chosen).size == len(chosen) and np.array_equal(
        product[a], product[b]
    )
    v0, v1 = v[a], v[b]
    sd = np.sqrt((v0.var(0) + v1.var(0)) / 2)
    diff = (v0 - v1).mean(0) / np.maximum(sd, 1e-8)
    gap = np.abs(v0 - v1)
    stats = dict(
        eligible=ref["switch"]["n"],
        unmatched=ref["switch"]["n"] - len(a),
        mean_gap_sd=diff.tolist(),
        balanced=bool(np.max(abs(diff)) <= 0.25),
        gap_p95=np.quantile(gap, 0.95, axis=0).tolist(),
        address=digest(raw[chosen].tolist()),
    )
    for label, t in [("switch", a), ("null", b)]:
        d = {}
        support(d, np.arange(len(raw)), t, product, end)
        stats[label] = d
    stats["supported"] = all(stats[k]["sufficient"] for k in ["switch", "null"])
    if not stats["balanced"] or not stats["supported"]:
        raise ValueError("coverage or pairing balance failed")
    ids = ids[chosen]
    # Snapshot ticks are used only when they fit every observed price in the window.
    tick = tick[chosen]
    quotes = panel.tape[ids[:, None] + np.arange(512), 1:] / 1e4
    ratio = quotes / np.where(tick > 0, tick, 1)[:, None, None]
    tick[np.abs(ratio - np.rint(ratio)).max((1, 2)) >= 1.0e-6] = 0
    return Pairing(
        n,
        side,
        ids,
        raw[chosen, 1:5],
        product[chosen],
        end[chosen] // 40320,
        tick,
        v[chosen],
        stats,
    )


def prepare(folder, ticks):
    panel = Panel(folder, ticks)
    if panel.spec != read(ROOT / "configs/windows.json"):
        raise ValueError("Unexpected address set")
    screen = read(ROOT / "configs/screen.json")
    cells = {}
    for n in SPANS:
        for side in (1, -1):
            k = name(n, side)
            a, b = [
                pair(panel, phase, n, side, screen["periods"][period][k])
                for phase, period in [("write", "early"), ("read", "late")]
            ]
            assert panel.tape[a.idx + 511, 0].max() < panel.tape[b.idx, 0].min()
            cells[k] = (a, b)
            print(
                k,
                "matched early/late",
                a.count,
                b.count,
                "support",
                a.stats["supported"],
                b.stats["supported"],
                "balanced",
                a.stats["balanced"],
                b.stats["balanced"],
                flush=True,
            )
    plan = dict(
        windows=panel.spec, cells={k: [a.stats, b.stats] for k, (a, b) in cells.items()}
    )
    return panel, cells, plan
