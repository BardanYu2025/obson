"""Real arithmetic only. Never import a network or open a development price."""

from pathlib import Path
import sys
import json
import hashlib
import numpy as np
from .measure import controls

ROOT = Path(__file__).resolve().parents[1]


def safe(p, sha):
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha


def main():
    cf = json.loads((ROOT / "configs/source.json").read_text())
    cache = ROOT.parents[1] / cf["base"]
    for name, sha in cf["cache"].items():
        safe(cache / name, sha)
    pairs = ROOT.parents[1] / cf["panels"]
    safe(pairs, cf["panels_sha"])
    with np.load(pairs, allow_pickle=False) as p:
        rows = p["training"]
        names = p["names"]
    m = json.loads((cache / "catalog.json").read_text())
    table = [
        (i, i + total, pr, ct)
        for pr, ct, period, part, i, total in m["runs"]
        if part == "train" and period == 1
    ]
    owner = {}
    for lo, hi, pr, ct in table:
        owner[lo] = (hi, pr, ct)
    first = np.array(sorted(owner))
    b = np.memmap(cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)])
    for a, d, p, blk in rows:
        obs = []
        for k in [a, d]:
            hi, pr, ct = owner[first[np.searchsorted(first, k, side="right") - 1]]
            assert (
                k + 513 <= hi
                and pr == names[p]
                and pr not in ("IF", "SA", "OI", "lh", "sn")
            )
            obs.append(ct)
        assert obs[0] != obs[1] and np.array_equal(
            b["m"][a : a + 513], b["m"][d : d + 513]
        )
    assert len(rows) == 3832
    # Only train prices. Use the two internal nonoverlapping 96-minute slots.
    ofs = 1 + np.array([64, 352])[:, None] + np.arange(96)

    def get(side):
        return np.log(b["x"][rows[:, side, None, None] + ofs, :4])

    a, d = get(0), get(1)
    # Descriptive wrong-date control by product, no inferential reuse across blocks.
    reverse = np.full(len(rows), -1)
    for p in np.unique(rows[:, 2]):
        ids = np.flatnonzero(rows[:, 2] == p)
        for i in ids:
            other = ids[rows[ids, 3] != rows[i, 3]]
            reverse[i] = other[np.searchsorted(other, i) % len(other)]
    sizes = np.unique(rows[:, 3], return_counts=True)[1]
    counts = dict(
        n=len(rows),
        products=len(np.unique(rows[:, 2])),
        blocks=len(sizes),
        effective=float(sizes.sum() ** 2 / (sizes @ sizes)),
    )
    base = controls(a, d)
    off = controls(a, d[reverse])
    return dict(
        counts=counts,
        scores={
            k: dict(
                matched=float(base[k].mean()),
                different_block=float(off[k].mean()),
                ties=int((base[k] == 0.5).sum()),
            )
            for k in base
        },
    )


if __name__ == "__main__":
    with open(sys.argv[1], "x") as f:
        json.dump(main(), f, indent=2, allow_nan=False)
