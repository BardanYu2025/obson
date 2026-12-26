"""Read-only binding to the original study partitions."""

import numpy as np

from .identity import CFG, ROOT, read
from .legacy import weights

BLOCK = 28 * 1440


class Data:
    def __init__(self, folder, ticks):
        self.tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
        self.runs = read(folder / "runs.json")
        self.ticks = ticks
        self.full = {}
        self.short = {}
        self.lookup = {}
        self.training = {k: [] for k in CFG["periods"]}
        end = 0
        expected = read(ROOT / "configs/coverage.json")["native"]
        for p, c, k, s, j, n in self.runs:
            assert j == end and n > 0 and s in ("train", "calibration", "development")
            end += n
            if s == "train":
                self.training[k].append((j, n))
            panel = self.full.setdefault((s, k), [])
            cold = self.short.setdefault((s, k), [])
            if n < 512:
                cold.append([p, c, j, int(self.tape[j + n - 1, 0]) // BLOCK, n, k])
            for u in range(j, end - 511, 512):
                r = [p, c, u, int(self.tape[u + 511, 0]) // BLOCK, 512, k]
                panel.append(r)
                if s == "development" and k == 1:
                    self.lookup[c, int(self.tape[u, 0])] = (r, end - u)
        assert len(self.tape) == end
        for (s, k), panel in self.full.items():
            r = expected[f"{s}_{k}"]
            assert len(panel) == r["full"] and len(self.short[s, k]) == r["short_runs"]
        self.core = []
        for p, c, t, b in read(ROOT / "configs/legacy.json"):
            r, left = self.lookup[c, t]
            assert r[0] == p and r[3] == b
            self.core.append(r)
        assert len(self.core) == 648
        q, tick = self.arrays(self.core)
        from .identity import digest

        assert digest(tick.tolist()) == CFG["tick_sha"]
        self.support = dict(
            full=weights(self.core),
            tick=weights([r for r, k in zip(self.core, tick) if k > 0]),
        )

    def arrays(self, rows, n=None):
        if n is None:
            n = rows[0][4]
            assert all(r[4] == n for r in rows)
        else:
            assert all(n <= self.lookup[r[1], int(self.tape[r[2], 0])][1] for r in rows)
        ix = np.array([v[2] for v in rows])[:, None] + np.arange(n)
        q = self.tape[ix, 1:] / 1e4
        tick = np.array([self.ticks.get(r[1], 0.0) for r in rows])
        a = q / np.where(tick > 0, tick, 1.0)[:, None, None]
        tick[np.abs(a - np.rint(a)).max((1, 2)) >= 1e-6] = 0
        return q, tick
