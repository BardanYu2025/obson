"""Independent searches. No directions, strata, review answers or target statistics."""

import numpy as np
import torch
from . import controls, search, storage
from .identity import CFG, check, save, read, stamp
from .inference import batch
from .universe import EXTRA


def methods():
    return ["price"] + [k for a in CFG["arms"] for k in (a, a + "-init")] + list(EXTRA)


def rows(work, plan, k, tape, idx):
    if k in EXTRA:
        return controls.vectors(k, tape, idx)
    v, _ = search.embeddings(
        work / k, plan, None, tape, idx, k in CFG["arms"], replay_only=True
    )
    return v


def exhaustive(v, products, lib, q, dev):
    # Subsets are sorted by global row ID, including in matched samples.
    if len(lib) < 5 or not len(q) or not np.all(np.diff(lib) > 0):
        raise ValueError("invalid gallery")
    if (
        len(products) != len(v)
        or lib[0] < 0
        or lib[-1] >= len(v)
        or q.min() < 0
        or q.max() >= len(v)
        or np.intersect1d(lib, q).size
        or not np.all(np.diff(q) > 0)
    ):
        raise ValueError("overlapping or invalid query and library indices")
    _, p = np.unique(products, return_inverse=True)
    u = torch.from_numpy(search.unit(v[lib])).to(dev)
    top = []
    cos = []
    for s in batch(len(q), CFG["tile"]):
        r = q[s]
        a = torch.from_numpy(search.unit(v[r])).to(dev)
        scores = (a @ u.T).cpu().numpy()
        if not (abs(scores) <= 1.0000000001).all():
            raise FloatingPointError("cosine")
        scores[p[r, None] == p[None, lib]] = -np.inf
        winner, value = search.best(scores, 5)
        top.append(lib[winner])
        cos.append(value)
    return np.concatenate(top), np.concatenate(cos)


def validate(ids, scores, products, lib, q):
    assert ids.shape == scores.shape == (len(q), 5) and ids.dtype.kind in "iu"
    assert np.isin(ids, lib).all() and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
    assert (products[ids] != products[q, None]).all()
    assert (abs(scores) <= 1.0000000001).all()
    diff = np.diff(scores, axis=1)
    assert (diff <= 0).all() and (np.diff(ids, axis=1)[diff == 0] > 0).all()


def extend(work, plan, ranks, panels, tape, idx, dev):
    # Keep only the original five groups in ranks.json. A second receipt is mandatory.
    folder = work / "additional"
    refs = {}
    for k in methods():
        print("Independent galleries", k, flush=True)
        path = folder / k / "extra.npz"

        def make():
            v = rows(work, plan, k, tape, idx)
            out = {}
            for name, (lib, q) in panels.items():
                if name == "main" and k not in EXTRA:
                    continue
                top, cos = exhaustive(v, idx.products, lib, q, dev)
                out[name + "_top"] = top
                out[name + "_cos"] = cos
            return out

        refs[k] = storage.materialize(path, plan, make)
    meta = dict(plan=plan, main=stamp(work / "ranks.json"), files=refs)
    seal = work / "extra-ranks.json"
    if not seal.exists():
        save(seal, meta)
    if read(seal) != meta:
        raise ValueError("supplement seal changed")
    by_panel = {n: {} for n in panels}
    for k, ref in refs.items():
        path = folder / k / "extra.npz"
        check(path, ref)
        z = storage.arrays(path)
        for n, (lib, q) in panels.items():
            if n == "main" and k not in EXTRA:
                ids, score = ranks[k]["top"], ranks[k]["cos"]
            else:
                ids, score = z[n + "_top"], z[n + "_cos"]
            validate(ids, score, idx.products, lib, q)
            by_panel[n][k] = (ids, score)
    return by_panel


def dots(u, q, ids):
    out = []
    for s in batch(len(q), 128):
        out.append(np.einsum("ij,ikj->ik", u[q[s]], u[ids[s]]))
    return np.concatenate(out)


def shortlist(v, k, panels, global_top):
    # Called only after all independent results have been sealed.
    u = search.unit(v)
    short = {}
    for name, (_, q) in panels.items():
        ranks = global_top[name]
        ids, cos = ranks[k]
        values = dots(u, q, ids)
        np.testing.assert_allclose(values, cos, atol=1e-10, rtol=0)
        # Preserve the original independent CPU reducer for the candidate five.
        short[name] = dots(u, q, ranks["price"][0])
    return short
