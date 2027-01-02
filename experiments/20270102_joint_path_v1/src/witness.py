"""Finite controls, no fitting of model parameters."""

import itertools
import numpy as np
from base import ensure
from contrast import energy, odds_null, word_groups, code


def controls():
    def score(x):
        return [float(energy(x, x, v).mean()) for v in (False, True)]

    # Two independent copies. A joint distance can detect a product even though
    # the two halves can be supplied independently.
    cells = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    splice = cells[None].astype(float)
    r = dict(copy=score(splice))
    act = np.array([1, -1, -1, 1])
    r["scale"] = score((3 + act)[None, :, None] * np.array([1.0, -1, 1, -1]))
    r["scale_sign"] = score(
        np.sign((3 + act)[None, :, None] * np.array([1.0, -1, 1, -1]))
    )
    edge = np.tile(np.array([1.0, 1.0, -1.0, -1.0]), (1, 4, 1))
    edge[0, :, 0] = act
    r["edge"] = score(edge)
    r["edge_trimmed"] = score(edge[:, :, 1:-1])
    # True three-way dependence. Within each visible quadrant take two
    # independent draws from the conditional distribution at opposite cells.
    w = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    pos = w[w.prod(1) > 0]
    neg = w[w.prod(1) < 0]
    ensure(
        np.allclose(pos.mean(0), neg.mean(0)) and np.allclose(pos.T @ pos, neg.T @ neg),
        "moments",
    )
    p = np.repeat(pos, 4, axis=0)
    q = np.tile(pos, (4, 1))
    n = np.repeat(neg, 4, axis=0)
    m = np.tile(neg, (4, 1))
    r["triple"] = score(np.stack((p, n, m, q), 1))
    # Odds-additive evidence has no independent three-factor term.
    h = np.array([[21, 1], [7, 3], [7, 3], [7, 27]], float)
    zero = np.zeros(2, int)
    r["odds_only_max_error"] = float(abs(odds_null(h, zero) - h).max())
    # Same first and last, same bag, only order of the two middle letters changes.
    t = np.ones((4, 81))
    left, right = code(np.array([[1, -1, 1, -1], [1, 1, -1, -1]]))
    t[:, left] += 12 + 10 * act
    t[:, right] += 12 - 10 * act
    g = word_groups()
    r["hidden_order_peak"] = float(np.max(abs(odds_null(t, g["ends"]) - t)))
    u = np.ones_like(t)
    u[:, left] += 12 + 10 * act
    u[:, right] += 12 + 10 * act
    r["bag_only_max_error"] = float(abs(odds_null(u, g["ends"]) - u).max())
    ensure(r["copy"][0] > 0 and abs(r["copy"][1]) < 1e-12, "copy")
    ensure(r["triple"][1] > 0 and r["scale"][1] > 0 and r["edge"][1] > 0, "positive")
    ensure(abs(r["scale_sign"][1]) + abs(r["edge_trimmed"][1]) < 1e-12, "guards")
    ensure(
        r["odds_only_max_error"] < 1e-7
        and r["hidden_order_peak"] > 9
        and r["bag_only_max_error"] < 1e-7,
        "odds",
    )
    return r
