"""Price tape for the three study partitions only. Integers in 1e-4 quotes."""

import os
from pathlib import Path
import numpy as np
from .identity import (
    ROOT,
    atomic,
    read,
    save,
    stamp,
    check,
    CFG,
    offline_ticks,
    sha,
    SOURCE,
)
from .legacy import weights

BLOCK = 28 * 1440


def make(folder, source):
    from .raw import native

    runs = []
    pos = 0
    with atomic(folder / "bars.i8") as tmp, tmp.open("wb") as out:
        for p, c, k, s, t, q in native(source):
            assert len(q) == len(t) and len(q) > 0
            np.column_stack([t, q]).astype("<i8", copy=False).tofile(out)
            runs.append([p, c, k, s, pos, len(t)])
            pos += len(t)
    save(folder / "runs.json", runs)


def stamps(folder):
    return {k: stamp(folder / k) for k in ["bars.i8", "runs.json"]}


def market(work):
    folder = work / "inputs"
    expected = read(ROOT / "configs/tape.json")
    if not (folder / "runs.json").exists() or not (folder / "bars.i8").exists():
        packed = Path(
            os.environ.get(
                "BABEL_TAPE", str(work.parent / "babel-history-inputs.tar.gz")
            )
        )
        existing = Path(
            os.environ.get(
                "BABEL_VERIFIED_INPUTS",
                str(work.parent / "babel-price-geometry-v1" / "inputs"),
            )
        )
        if all((existing / k).is_file() for k in expected["files"]):
            import shutil

            for k, ref in expected["files"].items():
                check(existing / k, ref)
                with atomic(folder / k) as tmp:
                    shutil.copyfile(existing / k, tmp)
            print("Copied exact prior market inputs only", existing, flush=True)
        elif packed.is_file():
            import tarfile
            import shutil

            check(packed, expected["pack"])
            with tarfile.open(packed, "r:gz") as tar:
                for k in ["bars.i8", "runs.json"]:
                    with atomic(folder / k) as temp, temp.open("wb") as f:
                        shutil.copyfileobj(tar.extractfile(k), f)
        else:
            print(
                "Rebuilding from the original month contracts including short runs",
                flush=True,
            )
            make(folder, Path(os.environ["BABEL_DATA"]))
    for name, ref in expected["files"].items():
        check(folder / name, ref)
    ticks = offline_ticks()
    if not ticks:
        p = Path(os.environ["BABEL_TICKS"])
        assert sha(p) == SOURCE["table_sha"]
        ticks = read(p)
    return Data(folder, ticks)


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
