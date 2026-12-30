"""Canonical queries, nested gallery and excluded history. No network scores."""

from .identity import ROOT, read, digest
from dataclasses import dataclass
import hashlib
import numpy as np

DAYBLOCK = 28 * 1440
SCOPE = read(ROOT / "configs/scope.json")


def hash_ids(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def bank(a, b):
    p, _, end = a["calendar"]
    q, start, now = b["calendar"]
    assert end.max() < start.min()
    blocks, group = np.unique(now // DAYBLOCK, return_inverse=True)
    by_time = np.unique(end // DAYBLOCK, return_inverse=True)[1] % len(blocks)
    pools = [[] for _ in blocks]
    for k in np.unique(end // DAYBLOCK):
        ids = np.flatnonzero(end // DAYBLOCK == k)
        for prod in np.unique(p[ids]):
            j = ids[p[ids] == prod]
            if len(j) >= 8:
                pools[by_time[j[0]]].append((prod, j))
    rng = np.random.default_rng(189)
    ids = []
    for prod, t in zip(q, group, strict=True):
        options = [x for other, x in pools[t] if other != prod]
        if not options:
            raise ValueError("No cross-product gallery")
        ids.append(rng.choice(options[rng.integers(len(options))], 8, replace=False))
    ids = np.stack(ids)
    assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
    assert (p[ids] != q[:, None]).all() and (p[ids] == p[ids[:, :1]]).all()
    assert ((end[ids] // DAYBLOCK) == (end[ids[:, :1]] // DAYBLOCK)).all()
    assert (by_time[ids] == group[:, None]).all()
    return ids, group


def itinerary(panel):
    # Only product, address and two timestamps per declared window.
    def meta(name):
        rows = panel.rows[name]
        ix = np.array([t[2] for t in rows], dtype="<i8")
        return dict(
            calendar=(
                np.asarray([r[0] for r in rows]),
                panel.tape[ix, 0],
                panel.tape[ix + 511, 0],
            ),
            index=ix,
        )

    early, q = meta("write"), meta("dev")
    ids, group = bank(early, q)
    counts = np.bincount(group)
    loads = [len(np.unique(ids[group == k])) for k in range(len(counts))]
    assert sum(loads) == len(np.unique(ids))
    snap = dict(
        candidate_offsets=hash_ids(early["index"][ids]),
        query_offsets=hash_ids(q["index"]),
        counts=counts.tolist(),
        loads=loads,
        products=len(set(q["calendar"][0])),
        effective=float(counts.sum() ** 2 / (counts @ counts)),
    )
    return ids, group, snap


@dataclass
class PanelIndex:
    offsets: np.ndarray
    products: np.ndarray
    contracts: np.ndarray
    history: np.ndarray
    queries: np.ndarray
    blocks: np.ndarray
    eight: np.ndarray
    allowed_counts: np.ndarray

    @property
    def m(self):
        return len(self.history)

    def address(self):
        return vars(self)

    def report(self):
        return dict(
            gallery=self.m,
            queries=len(self.queries),
            blocks=len(np.unique(self.blocks)),
            counts=np.quantile(self.allowed_counts, [0, 0.5, 1]).tolist(),
            comparisons=int(self.allowed_counts.sum()),
            identity={k: hash_ids(v) for k, v in self.address().items()},
        )


def select(panel):
    assert panel.spec == read(ROOT / "configs/windows.json")
    ids, b, snap = itinerary(panel)
    assert snap == read(ROOT / "configs/gallery.json")
    excluded = read(ROOT / "configs/exposed.json")
    blocked = np.unique(ids[excluded])
    lib = panel.rows["write"]
    allowed = ~np.isin([v[2] for v in lib], SCOPE["omitted"])
    allowed[blocked] = False
    ok = allowed[ids].all(1)
    ok[excluded] = False
    ix = np.flatnonzero(ok)
    pool = np.flatnonzero(allowed)
    assert len(ix) == SCOPE["size"] and digest(ix.tolist()) == SCOPE["query"]
    assert len(pool) == SCOPE["gallery"]
    small = np.searchsorted(pool, ids[ix])
    assert np.array_equal(pool[small], ids[ix])
    rows = [lib[i] for i in pool] + [panel.rows["dev"][i] for i in ix]
    p, c, t = zip(*rows, strict=True)
    p = np.asarray(p)
    t = np.array(t, dtype="<i8")
    assert (
        panel.tape[t[: len(pool)] + 511, 0].max() < panel.tape[t[len(pool) :], 0].min()
    )
    m = len(pool)
    possible = {v: int(np.count_nonzero(p[:m] != v)) for v in np.unique(p[m:])}
    counts = np.array([possible[v] for v in p[m:]])
    assert counts.min() >= 8 and np.all(p[small] != p[m:, None])
    return PanelIndex(t, p, np.asarray(c), pool, ix, b[ix], small, counts)


def quotes(tape, ids):
    return tape[ids[:, None] + np.arange(512), 1:]
