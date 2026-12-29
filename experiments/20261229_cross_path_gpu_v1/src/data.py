"""Sealed monthly bars. All columns other than OHLC are for eligibility or reporting only."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .identity import CFG, digest, read

CUT = int(np.datetime64("2021-01-01", "m").astype(int))
LIMIT = int(np.datetime64("2022-10-01", "m").astype(int))
DEV = int(np.datetime64("2023-01-01", "m").astype(int))
END = int(np.datetime64("2025-01-01", "m").astype(int))


@dataclass
class Windows:
    product: np.ndarray
    start: np.ndarray
    end: np.ndarray
    price: np.ndarray
    tick: np.ndarray

    def take(self, i):
        return Windows(
            *(v[i] for v in (self.product, self.start, self.end, self.price, self.tick))
        )

    def __len__(self):
        return len(self.end)

    @property
    def blocks(self):
        return self.end // (1440 * CFG["block_days"])

    @property
    def held(self):
        return np.isin(self.product, CFG["reserved"])


class Panel:
    def __init__(self, folder, ticks):
        self.tape = np.memmap(Path(folder) / "bars.i8", mode="r", dtype="<i8").reshape(
            -1, 5
        )
        self.ticks = ticks
        self.rows = {
            k: []
            for k in (
                "write",
                "read",
                "transfer",
                "dev",
                "witness",
                "train5",
                "train15",
                "dev5",
                "dev15",
            )
        }
        end = 0
        for p, c, period, split, start, n in read(folder / "runs.json"):
            assert (
                start == end
                and n > 0
                and split in ("train", "calibration", "development")
            )
            end += n
            if split == "calibration" or period not in (1, 5, 15):
                continue
            assert p not in ("lh", "IF", "sn", "OI", "SA")
            for j in range(start, end - 511, 512):
                first, last = map(int, self.tape[[j, j + 511], 0])
                row = (p, c, j)
                if split == "train":
                    assert first < last < LIMIT
                    if period == 1 and len(self.rows["witness"]) < 4:
                        self.rows["witness"].append(row)
                    if p in CFG["reserved"]:
                        if period == 1:
                            self.rows["transfer"].append(row)
                        continue
                    if last < CUT:
                        name = "write" if period == 1 else f"train{period}"
                    elif first >= CUT and period == 1:
                        name = "read"
                    else:
                        continue
                else:
                    assert DEV <= first < last < END
                    name = "dev" if period == 1 else f"dev{period}"
                self.rows[name].append(row)
        assert end == len(self.tape)
        for key, n in dict(
            write=24012,
            read=9901,
            transfer=5737,
            dev=14110,
            dev5=2178,
            dev15=541,
            witness=4,
        ).items():
            assert len(self.rows[key]) == n, (key, len(self.rows[key]))
        ids = np.sort(
            [r[2] for name, v in self.rows.items() if name != "witness" for r in v]
        )
        assert (np.diff(ids) >= 512).all()
        assert set(x[0] for x in self.rows["transfer"]) == set(CFG["reserved"])
        # Disjoint tape offsets alone would not detect a repeated physical bar.
        for name in ("write", "read", "dev", "transfer"):
            physical = {}
            for product, contract, offset in self.rows[name]:
                times = self.tape[offset : offset + 512, 0]
                if not (np.diff(times) > 0).all():
                    raise ValueError("Nonchronological bars")
                physical.setdefault((product, contract), []).append(times)
            for key, windows in physical.items():
                if np.unique(np.concatenate(windows)).size != 512 * len(windows):
                    raise ValueError(("duplicate contract clock", key))
        self.spec = {
            k: dict(n=len(v), addresses=digest(v)) for k, v in self.rows.items()
        }

    def get(self, name):
        rows = self.rows[name]
        i = np.array([r[2] for r in rows])
        price = self.tape[i[:, None] + np.arange(512), 1:] / 1e4
        ticks = np.array([self.ticks.get(c, 0.0) for _, c, _ in rows], dtype=float)
        assert (price > 0).all() and (ticks >= 0).all()
        for j in range(0, len(i), 512):
            s = slice(j, j + 512)
            a = price[s] / np.where(ticks[s] > 0, ticks[s], 1)[:, None, None]
            ticks[s][np.abs(a - np.rint(a)).max((1, 2)) >= 1e-6] = 0
        return Windows(
            np.asarray([r[0] for r in rows]),
            self.tape[i, 0],
            self.tape[i + 511, 0],
            price,
            ticks,
        )


def triples(w):
    # Query and two earlier candidates chosen by addresses alone, without replacement.
    # Sort each triple in reverse time. Require both candidates to finish before the query begins.
    ids = (
        np.random.default_rng(17117)
        .permutation(len(w))[: 3 * (len(w) // 3)]
        .reshape(-1, 3)
    )
    ids = np.take_along_axis(ids, np.argsort(-w.end[ids], axis=1), axis=1)
    p = np.sort(w.product[ids], axis=1)
    return ids[
        (w.start[ids[:, 0]] > w.end[ids[:, 1]])
        & (w.start[ids[:, 1]] > w.end[ids[:, 2]])
        & (p[:, 0] != p[:, 1])
        & (p[:, 1] != p[:, 2])
    ]


def period_rows(panel, phase):
    names = (
        ["write", "train5", "train15"]
        if phase == "preflight"
        else ["dev", "dev5", "dev15"]
    )
    for i, (n, p) in enumerate(zip(names, (1, 5, 15), strict=True)):
        w = panel.get(n)
        if phase == "preflight":
            valid = np.flatnonzero(w.tick > 0)
            w = w.take(np.random.default_rng(501 + i).choice(valid, 64, replace=False))
        yield str(p), w
