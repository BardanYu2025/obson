"""Supplement only. Never selects a winner and never changes the five-way primary decision."""

import numpy as np
from . import interior as inner, grade
from .identity import CFG, ROOT, read
from .universe import EXTRA
from .extension import methods

SCENES = ("first", "five", "close_pair")


def contrasts():
    return [
        (arm, other)
        for arm in CFG["arms"]
        for other in (arm + "-init", "price", *EXTRA)
    ]


def describe(x, ids, blocks):
    # x: [query,method,choice,metric]. All methods share the same query-block draws.
    x = x[ids]
    b, g = np.unique(blocks[ids], return_inverse=True)
    count, f = grade.bootstrap(g)
    eff = float(len(g) ** 2 / (count @ count))
    d = dict(
        queries=len(ids),
        blocks=len(b),
        effective=eff,
        below_original_support=eff < CFG["minimum_blocks"],
        means=x.mean(0).tolist(),
    )
    names = methods()
    pairs = contrasts()
    a, c = np.array([(names.index(a), names.index(c)) for a, c in pairs]).T
    # Reduce by block first to avoid treating simultaneous contracts as separate draws.
    sums = np.stack([x[g == i].sum(0) for i in range(len(b))])
    difference = sums[:, a] - sums[:, c]
    flat = difference.reshape(len(b), -1)
    d["paired_gain"] = (difference.sum(0) / len(g)).tolist()
    # Pointwise diagnostic intervals only, no pass flags or reuse of primary cutoffs.
    intervals = []
    for i in range(0, flat.shape[1], 64):
        samples = f @ flat[:, i : i + 64]
        intervals.append(np.quantile(samples, [0.025, 0.975], axis=0))
    d["paired_pointwise95"] = (
        np.concatenate(intervals, axis=1).reshape(2, *difference.shape[1:]).tolist()
    )
    return d


def evaluate(idx, panels, ranks, sims, tape, parts, calm, detail):
    names = methods()
    values = inner.prepare(tape, idx, parts)
    result = dict(
        exploratory=True,
        affects_primary=False,
        methods=names,
        contrasts=contrasts(),
        scenes=SCENES,
        metrics=inner.NAMES,
        shapes=dict(
            means="method,scene,metric",
            paired_gain="contrast,scene,metric",
            paired_pointwise95="low/high,contrast,scene,metric",
        ),
        panels={},
    )
    arrays = {}
    tables = {}
    for name, (lib, q) in panels.items():
        r = ranks[name]
        top, cos = r["price"]
        short = sims[name]
        assert set(r) == set(short) == set(names)
        winners, near, gap = inner.selections(top, cos, short)
        a = np.stack(
            [np.column_stack((r[k][0][:, 0], winners[k])) for k in names], axis=1
        )
        x = inner.measure(values, q, a.reshape(len(q), -1)).reshape(
            len(q), len(names), len(SCENES), -1
        )
        tables[name] = x
        mask = calm[q - idx.m]
        group = idx.blocks[q - idx.m]
        if name == "main":
            for k in CFG["arms"] + ["price"] + [arm + "-init" for arm in CFG["arms"]]:
                np.testing.assert_allclose(
                    x[:, names.index(k), 0, 1:4],
                    detail[k + "_order"][:, 0, :],
                    rtol=0,
                    atol=1e-14,
                )
                np.testing.assert_array_equal(
                    a[:, names.index(k), 1],
                    top[np.arange(len(q)), detail[k + "_shortlist_place"]],
                )
        record = dict(
            gap_quantiles=np.quantile(gap, [0, 0.5, 0.95, 1]).tolist(),
            first_margin_near=[
                int(((r[k][1][:, 0] - r[k][1][:, 1]) <= 2 * CFG["old_error"]).sum())
                for k in names
            ],
            changed_vs_price=(a != a[:, :1]).sum(0).tolist(),
            first_vs_initial=[
                int(
                    (a[:, names.index(k), 0] != a[:, names.index(k + "-init"), 0]).sum()
                )
                for k in CFG["arms"]
            ],
        )
        for label, sel in (
            ("all", np.arange(len(q))),
            ("complex", np.flatnonzero(mask)),
        ):
            if len(sel) == 0:
                record[label] = dict(queries=0, below_original_support=True)
                continue
            stats = describe(x, sel, group)
            stats["informative_queries"] = [
                int(np.count_nonzero((np.abs(v[q[sel]]) > 1e-12).any(1)))
                for v in values
            ]
            record[label] = stats
        result["panels"][name] = record
        for k, y in dict(
            library=lib,
            query=q,
            selected=a,
            near=near,
            gap=gap,
            by_query=x,
            shortlist_cos=np.stack([short[k] for k in names], axis=1),
        ).items():
            arrays[name + "_" + k] = y
    # Measure the change in paired advantage on the very same later queries.
    q = panels["matched_seen"][1]
    np.testing.assert_array_equal(q, panels["matched_unseen"][1])
    change = tables["matched_unseen"] - tables["matched_seen"]
    result["unseen_minus_seen"] = {}
    for label, sel in (
        ("all", np.arange(len(q))),
        ("complex", np.flatnonzero(calm[q - idx.m])),
    ):
        if len(sel):
            result["unseen_minus_seen"][label] = describe(
                change, sel, idx.blocks[q - idx.m]
            )
        else:
            result["unseen_minus_seen"][label] = dict(
                queries=0, below_original_support=True
            )
    return result, arrays


def check_arithmetic(result):
    base = result["panels"]["main"]
    expected = read(ROOT / "configs/price_replay.json")
    drift = {}
    for k in EXTRA:
        actual = [
            100 * base[which]["means"][result["methods"].index(k)][0][0]
            for which in ("all", "complex")
        ]
        drift[k] = float(abs(np.array(actual) - expected[k]).max())
    if not np.isfinite(list(drift.values())).all() or max(drift.values()) > 0.000501:
        raise ValueError(f"arithmetic control mismatch in points {drift}")
    return drift
