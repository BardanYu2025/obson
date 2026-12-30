"""Same frozen embeddings, same first five. No model or reconstruction at query time."""

import numpy as np
from base import norm, ensure

WIDTHS = (2, 4, 8, 16, 32, 64, 128, 256)


def both_sides(hl):
    ensure(hl.shape[1:] == (512, 2) and (hl > 0).all(), "positive high low")
    hi, lo = np.log(hl).transpose(2, 0, 1)
    ensure((hi >= lo).all(), "quote")
    mid = (hi + lo) / 2
    # Neighboring intervals. The middle two endpoints give one continuous boundary signal,
    # even for disjoint ranges. This value never replaces an actual observation.
    border = (np.minimum(hi[:, 1:], hi[:, :-1]) + np.maximum(lo[:, 1:], lo[:, :-1])) / 2
    level = norm(mid - mid.mean(1, keepdims=True))
    displacement = np.column_stack(
        [norm(mid[:, h:] - mid[:, :-h]) for h in WIDTHS]
    ) / np.sqrt(len(WIDTHS))
    bend = norm(np.diff(border, n=2, axis=1))
    return level, displacement, bend


def sims(fields, q, ids):
    parts = []
    for v in fields:
        out = np.zeros_like(ids, dtype=float)
        for i in range(0, len(q), 128):
            r = slice(i, i + 128)
            out[r] = np.einsum("ij,ikj->ik", v[q[r]], v[ids[r]])
        parts.append(out)
    return np.stack(parts, axis=2)


def safe(scores, eps=1e-12):
    # Zero means abstain. Never choose among multiple admissible candidates by payoff.
    ok = (scores[:, 1:] - scores[:, :1] > eps).all(-1)
    return np.where(ok.any(1), 1 + ok.argmax(1), 0), ok


def assignment(wins, j, groups):
    # How much of an improvement survives exactly preserving the promoted choices
    # and the replaced choices and reassigning both to the same eligible query group?
    # Implemented by within-group centering of QUERY FEATURES in paired_gain().
    n = np.bincount(groups)
    out = np.zeros((len(n), wins.shape[1]), dtype=float)
    np.add.at(out, groups, wins[j])
    return out[groups] / n[groups, None]


def paired_gain(fields, q, h, groups):
    vals = []
    for x in fields.values():
        mu = assignment(x, q, groups)
        vals.append(100 * np.einsum("ij,ij->i", x[q] - mu, x[h[:, 1]] - x[h[:, 0]]))
    return np.stack(vals, axis=1)
