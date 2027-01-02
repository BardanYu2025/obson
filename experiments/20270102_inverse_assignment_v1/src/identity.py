"""Exact finite worlds to check order and unmatched information."""

import itertools
import numpy as np
from base import ensure
from geometry import parts, references, apply, projector, geometry_scores
from windows import visible


def worlds(w):
    even = np.array([[-1, 0, 1], [0, 1, -1], [1, -1, 0]])
    odd = even[:, ::-1]

    def bars(q):
        a = np.full((len(q), w, 4), 100, dtype=int)
        a[:, :, 1] += 1
        a[:, :, 2] -= 1
        a[:, np.arange(2, 5) * (w // 5) - 1, 3] += q
        return a

    k = np.array(list(itertools.product(range(3), repeat=4)))
    left = bars(np.stack((even[k[:, 0]], odd[k[:, 1]]), axis=1).reshape(-1, 3)).reshape(
        -1, 2, w, 4
    )
    right = bars(
        np.stack((even[k[:, 2]], odd[k[:, 3]]), axis=1).reshape(-1, 3)
    ).reshape(-1, 2, w, 4)
    return left, right


def controls():
    out = {}
    for w in (5, 15):
        a, b = worlds(w)
        vis = visible(np.stack((a, b), axis=2).reshape(-1, 2, w, 4))
        ensure(np.all(vis == [1, 1, 0, 0]), "coarse ambiguity")
        for inner in (False, True):
            f = parts(a, b, np.full(len(a), 2), inner)
            ref = references(f)
            h = apply(ref, f)
            flipped = parts(a, b[:, ::-1], np.full(len(a), 2), inner)
            random = [(np.concatenate((x, x)), np.concatenate((y, -y))) for x, y in f]
            base = apply(references(random), f)
            ensure(
                abs(h["simple"].mean()) < 1e-10 and abs(h["position"].mean()) < 1e-10,
                "single-position leak",
            )
            ensure(
                h["extra"].mean() > 0
                and h["win"].mean() == 1
                and apply(ref, flipped)["win"].mean() == 0,
                "order",
            )
            ensure(np.max(np.abs(base["all"])) < 1e-10, "random dependence")
            anti = references(flipped)
            reverse = apply(anti, flipped)
            shared = geometry_scores(anti, flipped)
            ensure(
                reverse["win"].mean() == 1 and abs(shared["shared_all"].mean()) < 1e-10,
                "role ambiguity",
            )
            out[str(w) + "_" + str(inner)] = dict(
                n=len(a),
                reverse=reverse["all"].mean().item(),
                reverse_win=reverse["win"].mean().item(),
                shared_reverse=shared["shared_all"].mean().item(),
                bits=h["extra"].mean().item(),
                wins=h["win"].mean().item(),
                independent=base["all"].mean().item(),
            )
    for n in (3, 5):
        p = projector(n)
        x = np.indices((3,) * n).reshape(n, -1).T
        for j in range(n):
            ensure(np.max(abs(p @ np.eye(3)[x[:, j]])) < 1e-9, "additive")
    return out
