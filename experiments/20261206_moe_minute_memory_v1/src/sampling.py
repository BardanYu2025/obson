"""Index training addresses after all task-specific qualifications, before balancing."""

from collections import defaultdict
import hashlib

import numpy as np

from .common import CAPS, DESCRIPTION_POOLS, HORIZONS


def mask_support(sh, stop, good):
    """Use the latest possible pair of disjoint eight-minute holes before each endpoint."""
    segment, time = sh.segment[:stop], sh.time[:stop]
    bad = np.r_[0, np.cumsum(~good)]
    starts = np.arange(max(0, stop - 7))
    starts = starts[
        (bad[starts + 8] == bad[starts])
        & (time[starts + 7] - time[starts] == 7)
        & (segment[starts] == segment[starts + 7])
    ]
    if len(starts) < 2:
        return np.zeros(stop, dtype=bool)
    end = np.arange(stop)
    last = np.searchsorted(starts, end - 8, side="right") - 1
    first = np.searchsorted(starts, starts[last.clip(min=0)] - 8, side="right") - 1
    row = starts[first.clip(min=0)]
    return (last >= 0) & (first >= 0) & (row >= end - 64) & (segment[row] == segment)


def similarity_support(sh, stop):
    """An eligible redundant coarse bar has a contiguous range of legal endpoints."""
    minute = sh.bars[0][:stop]
    visible = minute["price_link"] & np.isfinite(minute["v"]).all(1)
    missing = np.r_[0, np.cumsum(~visible)]
    coverage = np.zeros(stop + 1, dtype=np.int32)
    for all_bars, cap in zip(sh.bars[1:], CAPS[1:]):
        bars = all_bars[: np.searchsorted(all_bars["b"], stop)]
        a, b = bars["a"], bars["b"]
        # price_link certifies a preceding valid close. Seven visible fields are
        # the gap, body, two wicks, volume and both OI values used by second_view.
        usable = (
            bars["price_link"]
            & np.isfinite(bars["v"]).all(1)
            & (missing[a] == missing[b + 1])
        )
        first = b + 17
        after_last = np.minimum(a + CAPS[0], stop)
        if len(bars) > cap:
            after_last[:-cap] = np.minimum(after_last[:-cap], b[cap:])
        usable &= first < after_last
        np.add.at(coverage, first[usable], 1)
        np.add.at(coverage, after_last[usable], -1)
    return np.cumsum(coverage[:-1]) > 0


def eligibility(sh, stop, has_tick):
    flags = sh.flags[:stop]
    end = np.arange(stop)
    clean = (end >= 65) & (flags[:, 0] == 0) & flags[:, 1].astype(bool)
    masks = {
        f"desc{h}": clean & flags[:, pool + 1].astype(bool)
        for h, pool in zip(HORIZONS, DESCRIPTION_POOLS)
    }
    if not has_tick:
        return masks
    good = np.isfinite(sh.bars[0]["v"][:stop, :4]).all(1)
    segment = sh.segment[:stop]
    previous = np.r_[-1, np.maximum.accumulate(np.where(good, end, -1))[:-1]]
    history = (
        clean
        & (previous >= 0)
        & (end - previous <= 64)
        & (segment[previous.clip(min=0)] == segment)
    )
    # A predecessor at row 64 can supply all 64 public queries.
    previous_clean = (flags[:, 0] == 0) & flags[:, 1].astype(bool)
    adjacent = np.r_[
        False,
        previous_clean[:-1] & (np.diff(sh.time[:stop]) == 1) & (np.diff(segment) == 0),
    ]
    masks.update(
        delta=history & adjacent,
        similar=history & similarity_support(sh, stop),
        mask=history & mask_support(sh, stop, good),
    )
    return masks


class BalancedPool:
    """Pick a product, its contract, its month and then an eligible row uniformly."""

    def __init__(self, cells):
        contracts = defaultdict(set)
        months = defaultdict(set)
        for product, contract, month in cells:
            contracts[product].add(contract)
            months[product, contract].add(month)
        ranges, masses = [], []
        self.product_endpoints = defaultdict(int)
        self.cells = len(cells)
        for (product, contract, month), parts in sorted(cells.items()):
            runs = np.concatenate(parts)
            lengths = runs[:, 2] - runs[:, 1]
            count = int(lengths.sum())
            ranges.append(runs)
            # The total mass is equal per eligible product, then per contract, then month.
            masses.append(
                lengths
                / (count * len(contracts[product]) * len(months[product, contract]))
            )
            self.product_endpoints[product] += count
        if not ranges:
            raise ValueError("Task has no qualified training endpoints")
        self.ranges = np.concatenate(ranges)
        cdf = np.cumsum(np.concatenate(masses), dtype=np.float64)
        self.cdf = cdf / cdf[-1]

    def draw(self, rng):
        sid, begin, stop = self.ranges[
            np.searchsorted(self.cdf, rng.random(), side="right")
        ]
        return int(sid), int(rng.integers(begin, stop))

    def summary(self):
        return dict(
            products=dict(self.product_endpoints),
            cells=self.cells,
            endpoints=sum(self.product_endpoints.values()),
            address_ranges_sha256=hashlib.sha256(
                self.ranges.astype("<i4", copy=False).tobytes()
            ).hexdigest(),
        )


class TrainingCorpus:
    def __init__(self, corpus, ticks):
        self.shard = corpus.shard
        self.ticks = ticks
        by_source = defaultdict(list)
        for group in corpus.groups:
            if group[4] == 0:
                by_source[group[0]].append(group)
        cells = defaultdict(lambda: defaultdict(list))
        for sid, groups in sorted(by_source.items()):
            stop = max(g[6] for g in groups)
            masks = eligibility(self.shard(sid), stop, str(sid) in ticks)
            for _, product, contract, month, _, lo, hi, *_ in groups:
                for key, valid in masks.items():
                    edges = (
                        np.flatnonzero(
                            np.diff(valid[lo:hi], prepend=False, append=False)
                        )
                        + lo
                    )
                    if len(edges):
                        starts, ends = edges.reshape(-1, 2).T
                        runs = np.column_stack(
                            (np.full_like(starts, sid), starts, ends)
                        ).astype(np.int32)
                        cells[key][product, contract, month].append(runs)
        self.pools = {
            key: BalancedPool(cells[key])
            for key in ("delta", "similar", "mask", *(f"desc{h}" for h in HORIZONS))
        }

    def draw_task(self, task, horizon, rng):
        name = f"desc{HORIZONS[horizon]}" if task == "desc" else task
        return self.pools[name].draw(rng)

    def summary(self):
        return {k: p.summary() for k, p in self.pools.items()}
