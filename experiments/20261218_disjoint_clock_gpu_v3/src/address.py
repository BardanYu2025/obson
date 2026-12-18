"""Extra eligibility, no network or learned results."""

from collections import defaultdict

import numpy as np

from .data import digest
from .identity import CFG, ROOT, read
from .panel import allocate, describe, design, raw_batch
from .questions import TURN, coverage, event, qualify
from .scope import mandate


def offday(rows, bars):
    # Rotate whole, time-disjoint histories at the same product and exact
    # Shanghai starting minute, keeping both views in development.
    swaps = np.full(len(rows), -1, dtype="i8")
    t = bars["m"][rows[:, 0] + 1].astype("i8")
    groups = defaultdict(list)
    for i, pr in enumerate(rows[:, 2]):
        groups[pr, t[i] % 1440].append(i)
    for group in groups.values():
        if len(group) > 1:
            swaps[group] = np.roll(group, 1)
    ok = swaps >= 0
    if (
        not np.array_equal(np.sort(swaps[ok]), np.flatnonzero(ok))
        or (t[swaps[ok]] // 1440 == t[ok] // 1440).any()
    ):
        raise ValueError("wrong-date control")
    return swaps


def turn_source(bars, rows):
    x = bars["x"][rows[:, 0, None, None] + TURN[None, :, None] + np.arange(-1, 2), :4]
    delta = np.diff(x[..., 3], axis=-1)
    a, b = delta.transpose(2, 0, 1)
    y = event(delta)
    # Exclusive truth strata. No price tolerance applied to model outputs.
    kind = np.select(
        [(a == 0) & (b == 0), (a == 0) ^ (b == 0), y == 0], [0, 1, 2], default=3
    )
    return y, kind.astype("i1")


def prepare_market(runs, bars):
    p = design(runs, bars)
    if {k: digest(v) for k, v in p.items()} != read(ROOT / "configs/addresses.json"):
        raise ValueError("Original data or exposure changed")
    s = qualify(runs, bars, p)
    purpose = mandate(s)
    allocate(p)
    p["offday"] = offday(p["opposite"], bars)
    expected = read(ROOT / "configs/prefix.json")
    extension = {
        k + str(seed)
        for k in ("index", "role", "mask", "split")
        for seed in CFG["seeds"]
    }
    prefix = {
        k: digest(v[: CFG["reference_step"]] if k in extension else v)
        for k, v in p.items()
    }
    if prefix != expected:
        raise ValueError("old data, role or visibility sequence changed")
    y, kind = turn_source(bars, p["turn"])
    non = coverage(p["turn"], (y == 0).sum(1))
    local = coverage(p["opposite"], np.ones(len(p["opposite"]), dtype="i8"))
    clock = coverage(p["opposite"], (p["offday"] >= 0).astype("i8"))
    if not (local["eligible"] and non["eligible"]):
        raise ValueError("Local order or non-turn coverage failed")
    extra = dict(
        order=local,
        nonturn=non,
        clock=clock,
        turn_classes=np.bincount(kind.ravel(), minlength=4).tolist(),
        exposure={k: digest(v) for k, v in p.items()},
    )
    for seed in CFG["seeds"]:
        ids = p["index" + str(seed)]
        if any(
            len(np.unique(chunk)) != len(p["training"])
            for chunk in np.split(ids, CFG["epochs"])
        ):
            raise ValueError("incomplete cycle")
        roles = p["role" + str(seed)]
        counts = np.stack(
            [np.bincount(ids[roles == r], minlength=len(p["training"])) for r in (0, 1)]
        )
        if counts.min() < CFG["epochs"] // 2 or np.max(abs(counts[0] - counts[1])) > 1:
            raise ValueError("unbalanced roles")
        if not np.isin(p["split" + str(seed)], [0, 1]).all():
            raise ValueError("mask")
        old, new, other, show, left = raw_batch(bars, p, seed, 0)
        if not (
            np.all(show.sum(1) == 256)
            and np.all(left[:, ::2] != left[:, 1::2])
            and np.all(left == left[0])
            and np.isfinite([old, new, other]).all()
        ):
            raise ValueError("first batch")
        if np.any(new[:, 0, 0]) or not np.array_equal(new[:, 1:-1], old[:, 2:]):
            raise ValueError("adjacent price history")
    base = dict(
        protocol=CFG, support=s, mandate=purpose, new_support=extra, market=describe(p)
    )
    return p, base
