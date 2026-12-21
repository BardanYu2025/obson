"""Address and arithmetic gates. No market model calls here."""

import hashlib
import json
import numpy as np
from .identity import CFG
from .data import collect, plan, digest
from .questions import coverage, qualified, Questions, find_wicks, WICK_GROUPS
from .measure import planning
from .grid import turns
from .size import all_sizes


def accuracy(p):
    # Each eligible center once. Centers 8..510 are shared by offsets 0..7.
    left = turns(p.raw[..., 3].reshape(-1, 735))
    right = turns(p.grid[..., 3].reshape(-1, 735), 50)
    total = left != 0
    common = total[:, 7:510]
    good = left == right
    assert p.err <= 0.00500001
    return dict(
        max_abs=p.err,
        storage=all_sizes(p),
        turns=int(total.sum()),
        false=int((~total & ~good).sum()),
        recall=float(good[total].mean()),
        false_alarm=float(1 - good[~total].mean()),
        stable=float(good[:, 7:510][common].mean()),
    )


def physical(s):
    return (
        s["recall"] >= 0.99
        and s["false_alarm"] <= 0.001
        and s["stable"] >= 0.99
        and s["max_abs"] <= 0.00500001
        and s["storage"]["mean"] <= 3072
    )


def identity(p):
    h = hashlib.sha256(json.dumps(p.rows, separators=(",", ":")).encode()).hexdigest()
    return dict(
        pairs=len(p),
        products=len(np.unique(p.product)),
        addresses=h,
        grid=digest(p.grid),
    )


def prepare(a, runs):
    train = collect(a, runs, "train")
    valid = collect(a, runs, "calibration")
    test = collect(a, runs, "development")
    first = np.unique(train.block)[:24]
    leave = np.isin(train.block, first)
    estimate = planning(Questions(train.sub(np.flatnonzero(leave))), test)
    train = train.sub(np.flatnonzero(~leave))
    cal, dev = Questions(valid), Questions(test)
    support = coverage(dev)
    if not all(qualified(v) for k, v in support.items() if k != "cross"):
        raise ValueError(("primary coverage", support))
    if estimate["detectable_80pct_99"] > 0.03:
        raise ValueError(("power", estimate))
    streams = {}
    exposure = {}
    for seed in CFG["seeds"]:
        stream = plan(seed, len(train))
        u = stream.reshape(-1, 5)
        assert len(np.unique(u[:, :2], axis=0)) == len(u)
        counts = np.bincount(u[:, 0], minlength=len(train))
        assert np.all(np.diff(np.sort(stream[:, :, 0], axis=1), axis=1) > 0)
        streams[seed] = stream
        exposure[str(seed)] = dict(
            sha=digest(stream),
            unique=len(u),
            minimum=int(counts.min()),
            maximum=int(counts.max()),
            product_pairs={
                str(pr): int(counts[train.product == pr].sum())
                for pr in np.unique(train.product)
            },
        )
    wick = {}
    for label, t in [("cal", cal), ("dev", dev)]:
        t.wicks = {
            name: find_wicks(t.p, far, 6000, lower) for name, far, lower in WICK_GROUPS
        }
        for a in t.wicks.values():
            assert set(a[:, 4:].ravel()) == {0, 1, 2}
        wick[label] = {k: [len(v), digest(v)] for k, v in t.wicks.items()}
    evidence = dict(
        train=identity(train),
        cal=identity(valid),
        dev=identity(test),
        estimate=estimate,
        streams=exposure,
        wick=wick,
        support=support,
        cross_status="diagnostic_only",
        physical=accuracy(test),
        classes=digest(dev.y),
        cross=digest(dev.cross),
    )
    if not physical(evidence["physical"]):
        raise ValueError("lattice protection")
    return train, cal, dev, streams, evidence


def locked(evidence):
    # Hash equality for every row and training view. Check floating gates independently.
    return {k: v for k, v in evidence.items() if k not in ("estimate", "physical")}
