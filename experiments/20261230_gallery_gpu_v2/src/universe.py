"""Window identities only. No model output or prices are used to build a gallery."""

import numpy as np
from .identity import ROOT, read
from .address import hash_ids

SPEC = read(ROOT / "configs/supplement.json")
EXTRA = tuple(SPEC["control_names"])
PANELS = ("main", "unseen", "matched_seen", "matched_unseen")


def split(idx, tape):
    # All indices in this module refer to the same full history+query array.
    old = np.arange(idx.m)
    q = np.arange(idx.m, len(idx.offsets))
    t = idx.offsets
    cut = int(np.datetime64(SPEC["cut"], "m").astype(int))
    early = q[tape[t[q] + 511, 0] < cut]
    late = q[tape[t[q], 0] >= cut]
    if not len(early) or not len(late):
        raise ValueError("missing year")
    p = idx.products
    shared = np.intersect1d(p[old], p[early])
    rng = np.random.default_rng(SPEC["matching_seed"])
    paired = ([], [])
    for product in shared:
        groups = [s[p[s] == product] for s in (old, early)]
        k = min(map(len, groups))
        for dest, ids in zip(paired, groups, strict=True):
            dest.append(rng.choice(ids, k, replace=False))
    a, b = (np.sort(np.concatenate(v)) for v in paired)
    np.testing.assert_array_equal(np.sort(p[a]), np.sort(p[b]))
    panels = dict(
        main=(old, q),
        unseen=(early, late),
        matched_seen=(a, late),
        matched_unseen=(b, late),
    )
    snap = dict(
        unseen=len(early),
        queries=len(late),
        cross_year=len(q) - len(early) - len(late),
        blocks=len(np.unique(idx.blocks[late - idx.m])),
        matched=len(a),
        shared_products=len(shared),
    )
    details = {}
    for name, (lib, query) in panels.items():
        assert (np.diff(lib) > 0).all() and (np.diff(query) > 0).all()
        assert tape[t[lib] + 511, 0].max() < tape[t[query], 0].min()
        num = {x: int(np.count_nonzero(p[lib] != x)) for x in np.unique(p[query])}
        counts = np.array([num[x] for x in p[query]], dtype="<i8")
        if counts.min() < 5:
            raise ValueError("short cross-product gallery")
        details[name] = dict(
            library=len(lib),
            queries=len(query),
            pairs=int(counts.sum()),
            allowed_counts=hash_ids(counts),
            gallery_ids=hash_ids(lib.astype("<i8")),
            query_ids=hash_ids(query.astype("<i8")),
        )
    assert (
        details["matched_seen"]["allowed_counts"]
        == details["matched_unseen"]["allowed_counts"]
    )
    return panels, dict(counts=snap, panels=details)


def verify(idx, tape):
    panels, snap = split(idx, tape)
    if snap["counts"] != SPEC["expected"] or snap != read(
        ROOT / "configs/universes.json"
    ):
        raise ValueError("year or product matching changed")
    return panels, snap
