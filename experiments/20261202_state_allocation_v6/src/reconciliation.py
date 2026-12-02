"""Compare direct and aggregated reads on exact, complete partitions of a parent bar."""

import numpy as np

from .common import PERIODS


def physical_bars(readout, anchor):
    close = anchor * np.exp(readout[:, 0])
    opening = close * np.exp(-readout[:, 2])
    return np.column_stack(
        (
            opening,
            np.maximum(opening, close) * np.exp(readout[:, 3]),
            np.minimum(opening, close) * np.exp(-readout[:, 4]),
            close,
            np.expm1(readout[:, 5:8]),
        )
    )


def aggregate_fields(children):
    return np.array(
        [
            children[0, 0],
            children[:, 1].max(),
            children[:, 2].min(),
            children[-1, 3],
            children[:, 4].sum(),
            children[0, 5],
            children[-1, 6],
        ]
    )


def reconcile(s, post):
    read = physical_bars(post, s.anchor)
    output = {}
    for parent in (1, 2, 3):
        for child in range(parent):
            parents = np.flatnonzero((s.period == parent) & (s.geom[:, 4] == 1))
            children = np.flatnonzero((s.period == child) & (s.geom[:, 4] == 1))
            starts = s.geom[children, 0]
            ends = s.geom[children, 1]
            counts = np.zeros(7, dtype=int)
            failures = np.zeros((3, 7), dtype=int)
            sums = np.zeros((3, 7))
            partitions = 0
            for i in parents:
                left, right = s.geom[i, :2]
                lo = np.searchsorted(starts, left)
                hi = np.searchsorted(ends, right, side="right")
                ix = children[lo:hi]
                if (
                    not len(ix)
                    or starts[lo] != left
                    or ends[hi - 1] != right
                    or not np.array_equal(starts[lo + 1 : hi], ends[lo : hi - 1])
                ):
                    continue
                partitions += 1
                # The first/last OI need only their own boundary. A sum or
                # extremum requires every contributing child for that field.
                truth = s.physical[i]
                child_truth = s.physical[ix].copy()
                child_truth[~np.isfinite(s.target[ix, 0]), :4] = np.nan
                supported = np.isfinite(truth) & np.isfinite(
                    aggregate_fields(child_truth)
                )
                supported[:4] &= np.isfinite(s.target[i, 0])
                counts += supported
                aggregated = aggregate_fields(read[ix])
                errors = np.abs(
                    [read[i] - truth, aggregated - truth, read[i] - aggregated]
                )
                good = np.isfinite(errors)
                failures += supported & ~good
                sums += np.where(supported & good, errors, 0)
            mean = sums / np.maximum(1, counts)
            output[f"{PERIODS[parent]}m_from_{PERIODS[child]}m"] = {
                "complete_partitions": partitions,
                "support": counts.tolist(),
                "failed": failures.tolist(),
                "mae": [
                    [
                        float(v) if n and not f else None
                        for v, n, f in zip(row, counts, fail)
                    ]
                    for row, fail in zip(mean, failures)
                ],
            }
    return output
