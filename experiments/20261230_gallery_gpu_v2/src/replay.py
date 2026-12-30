"""Checks can veto a run. Only sealed rankings enter these comparisons."""

import io
import numpy as np
from .identity import CFG, ROOT, check, SOURCE


def price(panel, idx, scores, source):
    w = panel.get("dev")
    with np.load(io.BytesIO(source), allow_pickle=False) as old:
        for name, values in [
            ("ids", [r[2] for r in panel.rows["dev"]]),
            ("blocks", w.blocks),
            ("ticks", w.tick),
        ]:
            np.testing.assert_array_equal(old[name], values)
        orig = np.column_stack([old["mae"], old["per"][:, 1:3]])[idx.queries]
    return verify_price(scores, orig)


def verify_price(scores, orig):
    if orig.shape != scores.shape or scores.shape[1] != 5:
        raise ValueError("coverage")
    drift = np.abs(scores - orig)
    peak = drift[:, :3].max(0)
    coverage = drift[:, 3:].mean(0)
    if (
        not np.isfinite(drift).all()
        or peak.max() > CFG["drift_bp"]
        or coverage.max() > 1e-5
    ):
        raise ValueError("price drift")
    return dict(
        max_drift_bp=peak.tolist(),
        mean_coverage_drift=coverage.tolist(),
        mean=scores.mean(0).tolist(),
    )


def aligned(ranks, idx, anchor):
    np.testing.assert_array_equal(anchor["ids"][idx.queries], idx.history[idx.eight])
    out = {}
    for k, d in ranks.items():
        a = anchor[k][idx.queries]
        b = d["eight"]
        if a.shape != b.shape:
            raise ValueError("old panel mismatch")
        err = float(np.abs(a - b).max())
        if not err <= (1e-9 if k == "price" else CFG["old_error"]):
            raise ValueError(f"{k} old cosine drift {err}")
        change = a.argmax(1) != b.argmax(1)
        gap = np.diff(np.sort(a, axis=1)[:, -2:], axis=1)[:, 0]
        if (gap[change] > 2 * err).any() or (k == "price" and change.any()):
            raise ValueError("old leader")
        out[k] = dict(max_cosine_error=err, switched=int(change.sum()))
    return out


def old8(ranks, idx):
    path = ROOT / "replay8.npz"
    check(path, SOURCE["old8"])
    with np.load(path, allow_pickle=False) as anchor:
        return aligned(ranks, idx, anchor)


def within(v, ranks, k, idx):
    """Independent CPU reduction after sealing. Only the price shortlist comes from another method."""
    from .search import unit

    scores = []
    m = idx.m
    u = unit(v)
    d = ranks[k]
    pool = ranks["price"]["top"]
    for j in range(0, len(idx.eight), 128):
        s = slice(j, j + 128)

        def cos(group):
            return np.einsum("ij,ikj->ik", u[m:][s], u[group[s]])

        np.testing.assert_allclose(cos(d["top"]), d["cos"][s], atol=1e-10, rtol=0)
        np.testing.assert_allclose(cos(idx.eight), d["eight"][s], atol=1e-10, rtol=0)
        scores.append(cos(pool))
    return np.concatenate(scores)
