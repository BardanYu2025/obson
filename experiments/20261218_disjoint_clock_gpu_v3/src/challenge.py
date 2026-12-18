"""Extra checks against a position-only order score and identical rolling inputs."""

from collections import defaultdict

import numpy as np

from .data import digest
from .identity import CFG
from .order import compare
from .questions import coverage, event
from .statistics import cells, dates, fscore, intervals, scalar

# 575 bars, absolute centers, local indices for all 64 window starts.
CENTERS = np.array([510, 64], dtype="i8")
EDGE_IX = CENTERS[None, :] - np.arange(64)[:, None]
EDGES = (("fresh", 0, 32), ("leaving", 32, 64))
VIEWS = {"local": ((0, 1), (1, 0)), "full": ((2, 2),)}


def neighbours(rows):
    # All members in the same product and 28-day block. Entire rotations
    # stay inside the same bootstrap unit. No sorting by price or scores.
    groups = defaultdict(list)
    for i, (_, _, pr, block) in enumerate(rows):
        groups[pr, block].append(i)
    ref = np.full(len(rows), -1, dtype="i8")
    for g in groups.values():
        if len(g) > 1:
            ref[g] = np.roll(g, 1)
    return ref


def edge_truth(bars, p):
    start = p["turn"][:, 0, None, None]
    c = bars["x"][start + CENTERS[None, :, None] + np.arange(-1, 2), 3]
    h = (c[:, :, 1] > c[:, :, 0]) & (c[:, :, 1] > c[:, :, 2])
    l = (c[:, :, 1] < c[:, :, 0]) & (c[:, :, 1] < c[:, :, 2])
    return h.astype("i1") - l.astype("i1")


def support(bars, p):
    rows = p["opposite"]
    ref = neighbours(rows)
    valid = np.flatnonzero(ref >= 0)
    j = ref[valid]
    if (
        not np.array_equal(np.sort(j), valid)
        or (valid == j).any()
        or not np.array_equal(rows[valid, 2:], rows[j, 2:])
    ):
        raise ValueError("unmatched clock controls")
    m = bars["m"]
    if not np.all(
        (m[rows[valid, 0] + 512] < m[rows[j, 0]])
        | (m[rows[j, 0] + 512] < m[rows[valid, 0]])
    ):
        raise ValueError("overlapping control histories")
    y = edge_truth(bars, p)
    dist = dict(within=coverage(rows, (ref >= 0).astype("i8")))
    for i, (name, _, _) in enumerate(EDGES):
        for k, flag in (("turn", y[:, i] != 0), ("false", y[:, i] == 0)):
            dist[name + "_" + k] = coverage(p["turn"], flag.astype("i8"))
    if not all(v["eligible"] for v in dist.values()):
        raise ValueError("insufficient diagnostic support")
    return dict(
        coverage=dist,
        neighbours_sha=digest(ref),
        edge_truth_sha=digest(y),
        centers=CENTERS.tolist(),
        class_counts=[np.bincount(a + 1, minlength=3).tolist() for a in y.T],
    )


def excess(views, p, *, within_only=False):
    # Each mode subtracts a history at the same slot before comparing
    # half-segment differences. A fixed template then has exactly zero score
    # margin, even with distinct templates on the two sides.
    rows = p["opposite"]
    out, raw = {}, {}
    schemes = [("within", neighbours(rows))]
    if not within_only:
        schemes.append(("clock", p["offday"]))
    for name, ref in schemes:
        valid = np.flatnonzero(ref >= 0)
        if not len(valid):
            if within_only:
                return {}, {}
            raise ValueError("no comparison histories")
        other = ref[valid]

        def residual(side, mode, valid=valid, other=other):
            x = views[side, mode]
            return x[valid] - x[other]

        for key, options in VIEWS.items():
            z = np.stack(
                [compare(residual(0, a), residual(1, b)) for a, b in options], 1
            )
            per = z.mean((1, 2))
            tag = name + "_" + key
            raw[tag] = z
            stats = dict(
                score=float(per.mean()),
                parents=len(valid),
                ties=int((z == 0.5).sum()),
                questions=z.size,
            )
            if name == "within":
                stats.update(scalar(per, rows[valid], dates(p)))
            out[tag] = stats
    return out, raw


def edge_scores(uv, y, p):
    from .scoring import rate

    rows = p["turn"]
    if (
        uv.shape != (len(rows), 64, 2, 2)
        or y.shape != (len(rows), 2)
        or not np.isfinite(uv).all()
    ):
        raise ValueError("bad edge readings")
    pred = event(uv)
    days = dates(p)
    out = {}
    for i, (name, start, end) in enumerate(EDGES):
        a = pred[:, start:end, i : i + 1]
        t = y[:, i : i + 1]
        neg = t[:, 0] == 0
        f = fscore(cells(t, a[:, :-1], a[:, 1:]), rows, days)
        bad = rate((a[:, :, 0] != 0).sum(1) * neg, neg * (end - start), rows, days)
        flips = rate(
            (a[:, 1:, 0] != a[:, :-1, 0]).sum(1),
            np.full(len(rows), end - start - 1),
            rows,
            days,
        )
        out[name] = dict(
            turn=f,
            false=bad,
            flips=flips,
            phase_hits=(a[:, :, 0] == t).sum(0).tolist(),
            centers=int((t != 0).sum()),
        )
    return out


def validate_challenge(reports, p):
    # A separate veto on attribution. Original 82 + 336 families are unchanged.
    from .scoring import difference

    gaps = {}
    for seed in CFG["seeds"]:
        group = reports[str(seed)]
        c = group["disjoint"]
        for key in VIEWS:
            name = "within_" + key
            r = c["challenge"][name]
            gaps[f"{seed}/{key}/chance"] = r["score"] - 0.5, np.array(r["influence"])
            for arm in ("prior", "aligned", "stop", "zero"):
                gaps[f"{seed}/{key}/{arm}"] = difference(
                    r, group[arm]["challenge"][name]
                )
        for edge, _, _ in EDGES:
            for k in ("turn", "false"):
                gaps[f"{seed}/{edge}/{k}"] = difference(
                    c["edges"][edge][k], group["prior"]["edges"][edge][k]
                )
    stats = intervals(gaps, dates(p))
    flags = {}
    for seed in CFG["seeds"]:

        def ok(name, limit=0, upper=False, seed=seed):
            d = stats["simultaneous"][f"{seed}/{name}"]
            return bool(
                d["informative"]
                and d["half_width"] < CFG["gain"]
                and (d["hi"] < limit if upper else d["lo"] > limit)
            )

        arms = reports[str(seed)]
        row = {}
        for key in VIEWS:
            row[key] = (
                all(
                    ok(key + "/" + name)
                    for name in ("prior", "aligned", "stop", "zero", "chance")
                )
                and arms["disjoint"]["challenge"]["clock_" + key]["score"] > 0.5
            )
        for edge, _, _ in EDGES:
            row[edge] = ok(edge + "/turn", -CFG["guard"]) and ok(
                edge + "/false", CFG["guard"], True
            )
        flags[str(seed)] = row
    stats.update(
        checks=flags,
        supported=all(all(x.values()) for x in flags.values()),
        interpretation="required for attributing a gain, cannot override original checks",
    )
    return stats
