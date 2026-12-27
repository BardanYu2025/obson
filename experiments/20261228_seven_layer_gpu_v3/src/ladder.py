"""Nested training addresses, sealed before reading the target values."""

from types import SimpleNamespace
import numpy as np
from .identity import ROOT, read, digest
from .horizon import address_clock, eligible, H, LOOK, targets
from .tape import BLOCK

DESIGN = read(ROOT / "configs/curve.json")
SIZES = ("small", "medium", "large")


def build(panel):
    rows, ends, medium = [], {}, []
    stride = DESIGN["stride"]
    if stride <= LOOK or 512 % stride:
        raise ValueError("training grid")
    for product, contract, start, end in panel.train_runs:
        for j in range(start, end - 511, stride):
            if (j - start) % 512 == 0:
                medium.append(len(rows))
            ends[j] = end
            rows.append((product, contract, j, int(panel.tape[j + 511, 0]) // BLOCK))
    ids = np.array([r[2] for r in rows])
    if not len(rows) or (np.diff(ids) < stride).any():
        raise ValueError("duplicated training addresses")
    if [rows[i] for i in medium] != panel.rows["train"]:
        raise ValueError("changed disjoint history addresses")
    clock = address_clock(panel.tape, rows, ends)
    val = panel.future["fit"]
    dev = panel.future["development"]
    boundaries = [
        int(clock[:, 1].max() + LOOK),
        int(val[:, 0].min()),
        int(val[:, 1].max() + LOOK),
        int(dev[:, 0].min()),
    ]
    if not (boundaries[0] < boundaries[1] and boundaries[2] < boundaries[3]):
        raise ValueError("label or history reaches next split")

    # A label span may touch the next adjacent run only when it has no target.
    # Count the usable part up to the longest eligible horizon in each split.
    def extent(times):
        horizon = np.zeros(len(times), dtype=np.int64)
        for h in H:
            horizon[eligible(times, h)] = h
        return horizon + 512

    # Also test the physical address space, even if two clocks were inconsistent.
    slots = np.r_[
        ids, [r[2] for r in panel.fit_rows], [r[2] for r in panel.rows["development"]]
    ]
    lengths = np.concatenate([extent(a) for a in (clock, val, dev)])
    split = np.repeat(np.arange(3), [len(ids), len(val), len(dev)])
    ordered = np.argsort(slots)
    for group in range(3):
        ends = np.maximum.accumulate(
            np.where(split[ordered] == group, (slots + lengths)[ordered], 0)
        )
        if np.any((split[ordered] != group) & (slots[ordered] < ends)):
            raise ValueError("physical overlap across splits")
    medium = np.array(medium)
    if len(medium) < DESIGN["small"]:
        raise ValueError("not enough historical windows")
    small = np.sort(
        np.random.default_rng(DESIGN["seed"]).choice(
            medium, DESIGN["small"], replace=False
        )
    )
    indices = dict(small=small, medium=medium, large=np.arange(len(rows)))
    spec = dict(boundaries=boundaries, full_hash=digest(rows), sizes={})
    fit = {}
    for name, index in indices.items():
        counts = dict(
            n=len(index),
            blocks=len(np.unique(clock[index, 1] // BLOCK)),
            addresses=digest(ids[index].tolist()),
        )
        fit[name] = {}
        for h in H:
            use = index[eligible(clock[index], h)]
            fit[name][h] = use
            counts[str(h)] = [len(use), digest(ids[use].tolist())]
        spec["sizes"][name] = counts
    return SimpleNamespace(rows=rows, clock=clock, fit=fit, spec=spec, ids=ids)


def qualify(panel):
    bank = build(panel)
    if bank.spec != DESIGN["expected"]:
        raise ValueError("different training rows, boundaries or horizon support")
    panel.bank = bank
    return bank.spec


def labels(panel):
    train = SimpleNamespace(
        rows={"train": panel.bank.rows},
        future={"train": panel.bank.clock},
        tape=panel.tape,
    )
    return targets(train, "train")
