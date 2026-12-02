"""Freeze the questions and their usable market periods without executing a model."""

from datetime import date, timedelta

import numpy as np

from .common import HORIZONS, ROOT, digest, identity, json_file, read_json
from .comparison import COMPONENTS, FAMILIES, METRICS, context_weeks, history_components
from .metrics import description_cases, history_evidence
from .views import sample

DESIGN = ROOT / "configs/selection_design.json"
WEEK_ZERO = date(1969, 12, 29)  # Monday of exchange market week zero.


def load_design():
    return read_json(DESIGN)


def support_id(mask):
    return identity([list(mask.shape), np.packbits(mask).tobytes().hex()])


def blocks(weeks, support, size, calendar):
    """Measure coincident support of every component within each market block."""
    first_minute = np.datetime64(calendar["development_start"], "m")
    last_exclusive = np.datetime64(
        calendar["development_last_inclusive"], "m"
    ) + np.timedelta64(1, "m")
    groups = weeks // size
    details, all_counts, full = [], [], []
    for group in np.unique(groups):
        ix = groups == group
        counts = support[ix].sum(axis=0)
        first = WEEK_ZERO + timedelta(weeks=int(group) * size)
        stop = first + timedelta(weeks=size)
        complete = bool(
            np.datetime64(first, "m") >= first_minute
            and np.datetime64(stop, "m") <= last_exclusive
        )
        details.append(
            {
                "start": first.isoformat(),
                "end": (stop - timedelta(days=1)).isoformat(),
                "complete_calendar_block": complete,
                "component_cases": counts.tolist(),
            }
        )
        all_counts.append(counts)
        full.append(complete)
    has = np.asarray(all_counts) > 0
    descriptions = has[:, len(COMPONENTS) :].reshape(len(has), 3, 6)
    covers = np.column_stack(
        (
            has[:, :2].all(1),
            has[:, 2 : len(COMPONENTS)],
            descriptions.all((1, 2)),
            descriptions.all(1),
        )
    )
    return {
        "weeks": size,
        "occupied": len(details),
        "complete": sum(full),
        "complete_with_all_components": int((covers.all(1) & full).sum()),
        "by_metric": {
            name: {"occupied": int(col.sum()), "complete": int((col & full).sum())}
            for name, col in zip(METRICS, covers.T)
        },
        "blocks": details,
    }


def build_design(corpus, stats, count, protocol):
    cases, rows = [], []

    def add(task, horizon, sid, row):
        shard = corpus.shard(sid)
        if shard.flags[row, 0] != 2:
            raise ValueError("Model selection requires a development endpoint")
        cases.append(
            [task, horizon, int(sid), int(row), (int(shard.trade_day[row]) + 3) // 7]
        )
        rows.append(np.zeros(len(COMPONENTS) + 18, dtype=bool))
        return shard

    for i in range(count):
        sid, row = corpus.draw(2, 0, np.random.default_rng([727, 2, 0, i]))
        sh = add(0, 0, sid, row)
        s = sample(sh, row, stats)
        # A truth-to-itself comparison determines availability, never model quality.
        info = history_evidence(s, s.target, s.target, stats)
        rows[-1][: len(COMPONENTS)] = np.isfinite(
            np.asarray(history_components(info), dtype=float)
        )
    for h, (sid, row) in description_cases(corpus, 2, count):
        sh = add(2, HORIZONS[h], sid, row)
        s = sample(sh, row, stats)
        cols = slice(len(COMPONENTS) + 6 * h, len(COMPONENTS) + 6 * (h + 1))
        rows[-1][cols] = np.isfinite(s.desc[6 * h : 6 * (h + 1)])
    if len(cases) != 4 * count:
        raise ValueError("Missing a horizon in the development selection cases")
    support = np.asarray(rows)
    weeks = np.array([c[-1] for c in cases])
    span = context_weeks(corpus, cases)
    config = protocol["comparison"]["development_blocks"]
    base = max(span, config["base_weeks_min"])
    tables = [
        blocks(weeks, support, size, protocol["calendar_split"])
        for size in (base, 2 * base)
    ]
    return {
        "case_columns": ["task", "description_minutes", "source", "row", "market_week"],
        "component_columns": [
            *COMPONENTS,
            *(f"{h}m_{f}" for h in HORIZONS for f in FAMILIES),
        ],
        "cases": cases,
        "truth_support_sha256": support_id(support),
        "truth_support_packed_hex": np.packbits(support).tobytes().hex(),
        "longest_context_weeks": span,
        "scales": tables,
        "minimum_complete_blocks": config["minimum_blocks"],
        "qualified": all(
            t["complete_with_all_components"] >= config["minimum_blocks"]
            for t in tables
        ),
    }


def verify_selection(cache, corpus, stats, protocol):
    """Only the released, source-bound design may enter the four-run study."""
    record = {
        "design_sha256": digest(DESIGN),
        "scales_sha256": digest(cache / "scales.json"),
    }
    expected = load_design()
    if not expected["qualified"]:
        raise ValueError(
            "Insufficient whole market blocks in the signed selection design"
        )
    memo = cache / "selection-support.json"
    if memo.is_file() and read_json(memo) == record:
        return record
    actual = build_design(
        corpus, stats, protocol["study_defaults"]["validation_endpoints"], protocol
    )
    if actual != expected:
        raise ValueError(
            "Actual development cases or market blocks differ from the prescore selection design"
        )
    json_file(memo, record)
    return record
