"""Validate native prices with the original per-window contract."""

import io
import numpy as np
from .identity import CFG
from .trials import archive


def scale(q):
    x = 1e4 * np.log(q / q[:, :1, :1])
    return (
        (x[:, :, 1] - x[:, :, 2]).sum(1) + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    ) / q.shape[1]


FIELDS = [
    "mae_bp",
    "miss",
    "window_miss",
    "far_miss",
    "recent_miss",
    "relative_mae",
    "grid_miss",
]
PINS = np.array(CFG["targets"]) - 1


def turns(x, y):
    u, v = np.diff(x, axis=1), np.diff(y, axis=1)
    real = u[:, 1:] * u[:, :-1] < 0
    pred = v[:, 1:] * v[:, :-1] < 0
    same = u[:, 1:] * v[:, 1:] > 0
    flat = (u[:, 1:] == 0) | (u[:, :-1] == 0)
    return np.stack(
        [
            a.sum(1)
            for a in [real, real & pred & same, ~real, ~real & pred, flat, flat & pred]
        ],
        1,
    )


def ratio(num, den):
    return float(num / den) if den else None


def turn_summary(a):
    t, h, n, f, g, r = a.sum(0)
    return dict(
        true=int(t),
        negative=int(n),
        recall=ratio(h, t),
        false=ratio(f, n),
        flat_false=ratio(r, g),
        nonflat_false=ratio(f - r, n - g),
    )


def metrics(q, p, tick):
    err = 1e4 * np.log(p / q)
    if not np.isfinite(err).all():
        raise FloatingPointError("price")
    e = np.abs(err)
    bad = e.max(-1) >= 0.5
    s = scale(q)
    grid = (np.max(np.abs(p - q), axis=2) >= 0.5 * tick[:, None]).mean(1)
    grid[tick <= 0] = np.nan
    mae = e.mean((1, 2))
    values = np.column_stack(
        (
            mae,
            bad.mean(1),
            bad.any(1),
            bad[:, :256].mean(1),
            bad[:, -64:].mean(1),
            np.where(s > 0, mae / np.maximum(s, 1.0e-30), np.nan),
            grid,
        )
    )
    u = tick > 0
    raw = turns(q[:, :, 3], p[:, :, 3])
    grid_turn = np.zeros_like(raw)
    grid_turn[u] = turns(
        np.rint(q[u, :, 3] / tick[u, None]), np.rint(p[u, :, 3] / tick[u, None])
    )
    return values, raw, grid_turn, err


def mean(x):
    ok = np.isfinite(x)
    return float(x[ok].mean()) if ok.any() else None


class Replay:
    def __init__(self, rows, prior):
        with np.load(io.BytesIO(prior), allow_pickle=False) as d:
            for k, col in [("ids", 2), ("blocks", 3)]:
                np.testing.assert_array_equal(d[k], np.array([r[col] for r in rows]))
            self.mae = d["mae"][:, 0]
            self.miss = 1 - d["per"][:, 1]
            self.ticks = d["ticks"]
        self.parts = []
        self.at = 0

    def add(self, s, q, p, ticks):
        assert self.at == s.start
        np.testing.assert_array_equal(ticks, self.ticks[s])
        v, raw, rounded, err = metrics(q, p, ticks)
        self.parts.append((v, raw, rounded, (np.abs(err) >= 0.5).any(2), err[:, PINS]))
        self.at += len(q)

    def finish(self, folder):
        assert self.at == len(self.mae)
        v, r, g, bad, pin = [np.concatenate(a) for a in zip(*self.parts)]
        drift = float(np.max(abs(v[:, 0] - self.mae)))
        diff = abs(v[:, 1] - self.miss)
        if not (drift <= CFG["drift_bp"] and diff.mean() <= 1e-5):
            raise ValueError("original development price mismatch")
        archive(
            folder / "replay.npz",
            values=v,
            raw=r,
            rounded=g,
            miss=bad,
            signed=pin,
            ticks=self.ticks,
        )
        seen = self.ticks > 0
        return dict(
            windows=self.at,
            drift_bp=drift,
            absolute_count_difference=int(round(diff.sum() * 512)),
            metrics=dict(zip(FIELDS, map(mean, v.T))),
            slot_errors=bad.sum(0).tolist(),
            pin_mae=np.abs(pin).mean((0, 2)).tolist(),
            raw=turn_summary(r),
            raw_on_grid=turn_summary(r[seen]),
            rounded=turn_summary(g[seen]),
            grid_n=int(seen.sum()),
        )
