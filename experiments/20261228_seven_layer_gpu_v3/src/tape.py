"""One-minute address binding. Do not generate or select a fit set based on answers."""

from pathlib import Path
import numpy as np
from .identity import ROOT, CFG, read, digest
from .questions import choose

BLOCK = 28 * 1440


def fit_indices(rows):
    # Stable hash of the address alone. No bar/label or eligibility lookup.
    n = CFG["fit_windows"]
    if len(rows) < n:
        raise ValueError("calibration incomplete")
    keys = [digest([CFG["partition_salt"], *r]) for r in rows]
    if len(set(keys)) != len(rows):
        raise ValueError("duplicate addresses")
    return np.sort(np.argsort(keys)[:n])


class Panel:
    def __init__(self, folder, ticks):
        self.tape = np.memmap(Path(folder) / "bars.i8", mode="r", dtype="<i8").reshape(
            -1, 5
        )
        self.ticks = ticks
        self.rows = {s: [] for s in ("train", "calibration", "development")}
        self.train_runs = []
        ends = {}
        end = 0
        for product, contract, k, s, start, n in read(folder / "runs.json"):
            assert start == end and s in self.rows and n > 0
            end += n
            if k == 1:
                if s == "train" and n >= 512:
                    self.train_runs.append((product, contract, start, end))
                for j in range(start, end - 511, 512):
                    ends[j] = end
                    self.rows[s].append(
                        (product, contract, j, int(self.tape[j + 511, 0]) // BLOCK)
                    )
        if end != len(self.tape):
            raise ValueError("bad run length")
        expected = read(ROOT / "configs/coverage.json")["native"]
        for s, rows in self.rows.items():
            assert len(rows) == expected[s + "_1"]["full"]
        self.fit = fit_indices(self.rows["calibration"])
        self.fit_rows = [self.rows["calibration"][i] for i in self.fit]
        ix = np.asarray([r[2] for r in self.fit_rows])
        self.fit_clock = np.column_stack(
            (self.tape[ix, 0], self.tape[ix + 511, 0], [r[3] for r in self.fit_rows])
        )
        from .horizon import address_clock

        self.future = dict(
            fit=address_clock(self.tape, self.fit_rows, ends),
            development=address_clock(self.tape, self.rows["development"], ends),
        )
        np.testing.assert_array_equal(self.future["fit"][:, :2], self.fit_clock[:, :2])
        dev_start = min(int(self.tape[r[2], 0]) for r in self.rows["development"])
        if not self.fit_clock[:, 1].max() < dev_start:
            raise ValueError("calibration/development time overlap")
        self.design = {
            "clock": digest(self.fit_clock.tolist()),
            "fit": digest(self.fit_rows),
            "fit_count": len(self.fit),
            "panels": {},
        }
        ref = read(ROOT / "configs/order-support.json")
        self.ids = {}
        self.addr = {}
        for s in ("calibration", "development"):
            rows = self.rows[s]
            ids, addr = choose(self.arrays(rows)[0])
            assert (
                len(ids) == ref[s]["conditional"]["n"] and len(rows) == ref[s]["native"]
            )
            self.ids[s] = ids
            self.addr[s] = addr
            self.design["panels"][s] = dict(
                n=len(rows),
                mothers=len(ids),
                rows=digest(rows),
                chosen=digest([ids.tolist(), addr.tolist()]),
            )
        bound = read(ROOT / "configs/panels.json")
        if bound != {
            "fit": self.design["fit"],
            **{k: v["rows"] for k, v in self.design["panels"].items()},
        }:
            raise ValueError("different price, time, or fit addresses")
        all_ids = np.sort([r[2] for rows in self.rows.values() for r in rows])
        assert (np.diff(all_ids) >= 512).all()
        self.design["gate_fit_overlap"] = int(
            len(np.intersect1d(self.ids["calibration"], self.fit))
        )

    def arrays(self, rows):
        ix = np.array([r[2] for r in rows])[:, None] + np.arange(512)
        q = self.tape[ix, 1:] / 1e4
        if (q <= 0).any():
            raise ValueError("nonpositive price")
        tick = np.array([self.ticks.get(r[1], 0.0) for r in rows])
        a = q / np.where(tick > 0, tick, 1.0)[:, None, None]
        tick[np.abs(a - np.rint(a)).max((1, 2)) >= 1e-6] = 0
        return q, tick
