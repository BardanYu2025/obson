"""The clock boundary is in one place. Labels are materialized for one split only."""

from pathlib import Path
import numpy as np
from .identity import ROOT, read, digest

SPEC = read(ROOT / "configs/horizons.json")
H = tuple(SPEC["horizons"])
LOOK = max(H)


def address_clock(tape, rows, ends):
    """Start, observation, then up to LOOK slots in the SAME run. No price access."""
    starts = np.array([r[2] for r in rows], dtype=np.int64)
    stop = np.array([ends[int(i)] for i in starts], dtype=np.int64)
    if (
        not len(starts)
        or (starts < 0).any()
        or (stop > len(tape)).any()
        or (starts + 511 >= stop).any()
    ):
        raise ValueError("invalid observation bounds")
    clock = np.full((len(rows), LOOK + 2), -1, dtype=np.int64)
    clock[:, 0] = tape[starts, 0]
    for j in range(LOOK + 1):
        ix = starts + 511 + j
        ok = ix < stop
        clock[ok, j + 1] = tape[ix[ok], 0]
    if not (clock[:, 0] < clock[:, 1]).all():
        raise ValueError("invalid past")
    return clock


def eligible(clock, h):
    if h not in H or clock.ndim != 2 or clock.shape[1] != LOOK + 2:
        raise ValueError("horizon")
    return (np.diff(clock[:, 1 : 2 + h], axis=1) == 1).all(1)


def purged(clock):
    """Last calibration block held forward. Include no straddling histories or labels."""
    from .tape import BLOCK

    group = clock[:, 1] // BLOCK
    val = group == group.max()
    fit = clock[:, 1] + LOOK < clock[val, 0].min()
    if not fit.any() or (fit & val).any():
        raise ValueError("no purged forward check")
    return fit, val


def qualify(panel):
    fit, dev = panel.future["fit"], panel.future["development"]
    if fit[:, 1].max() + LOOK >= dev[:, 0].min():
        raise ValueError("calibration outcome could touch a development history")
    train, val = purged(fit)
    out = {}
    for key, rows in (
        ("fit", panel.fit_rows),
        ("development", panel.rows["development"]),
    ):
        clock = panel.future[key]
        if len(clock) != len(rows):
            raise ValueError("clock count")
        starts = np.asarray([r[2] for r in rows])
        for h in H:
            valid = eligible(clock, h)
            name = f"{key}_{h}"
            fingerprint = [int(valid.sum()), digest(starts[valid].tolist())]
            if fingerprint != SPEC["expected"][name]:
                raise ValueError("future address coverage changed: " + name)
            out[name] = fingerprint
            if key == "fit":
                n = int((train & valid).sum())
                m = int((val & valid).sum())
                if n < SPEC["neighbors"] or not m:
                    raise ValueError("forward diagnostic coverage")
                out["forward_" + str(h)] = [n, m]
    return out


def targets(panel, split):
    """Never supply development returns to a reader. Use exact integer ties."""
    if split == "fit":
        rows = panel.fit_rows
    elif split in ("train", "development"):
        rows = panel.rows[split]
    else:
        raise ValueError("unknown partition")
    clocks = panel.future[split]
    output = {}
    base = np.asarray([r[2] + 511 for r in rows])
    for h in H:
        mask = eligible(clocks, h)
        ix = base[mask, None] + np.arange(h + 1)
        if not np.array_equal(panel.tape[ix, 0], clocks[mask, 1 : h + 2]):
            raise ValueError("future clock mismatch")
        close = panel.tape[ix, 4]
        if not (close > 0).all():
            raise ValueError("invalid label price")
        sign = np.sign(close[:, -1] - close[:, 0]).astype(int)
        ret = 1e4 * np.log(close[:, -1] / close[:, 0])
        path = 1e4 * np.log(close[:, 1:] / close[:, :-1])
        y = np.full((len(rows), 5), np.nan)
        y[mask] = np.column_stack(
            [np.eye(3)[sign + 1], ret, np.linalg.norm(path, axis=1)]
        )
        output[h] = y
    return output


def store_native(folder, rows, z, initial):
    """Independent prediction input. No history headlines, price tags or hidden states."""
    from .identity import atomic

    ids = np.asarray([r[2] for r in rows], dtype=np.int64)
    if any(
        a.dtype != np.float32 or a.shape != (len(ids), 4093) or not np.isfinite(a).all()
        for a in (z, initial)
    ):
        raise ValueError("bad native cache")
    with atomic(Path(folder) / "states.npz") as dest:
        with dest.open("wb") as f:
            np.savez(f, ids=ids, content=z, initial=initial)
