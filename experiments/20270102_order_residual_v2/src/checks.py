"""Three known distributions and an identifiability check. No optimization."""

import numpy as np
from base import ensure
from margins import additive, inner, delta, project, SIG


def controls():
    answer = {}
    # Conditional signs under balanced design. No finite sample smoothing here.
    for name, prob in [
        ("single", [0.25, 0.25, 0.75, 0.75]),
        ("odds", [1 / 17, 1 / 5, 1 / 5, 0.5]),
        ("pure", [0.875, 0.125, 0.125, 0.875]),
    ]:
        p = np.array(prob)
        h = np.stack([1 - p, p], 1).reshape(1, 2, 2, 2) * 340.0
        y = additive(h).reshape(4, 2)[:, 1] / 340.0
        truth = SIG @ p / 4
        null = SIG @ y / 4
        answer[name] = dict(
            interaction=float(truth), odds_only=float(null), extra=float(truth - null)
        )
    ensure(abs(answer["single"]["interaction"]) < 1e-9, "single")
    ensure(
        abs(answer["odds"]["interaction"]) > 0.03
        and abs(answer["odds"]["extra"]) < 1e-9,
        "odds",
    )
    ensure(abs(answer["pure"]["extra"] - 0.375) < 1e-9, "pure")
    # A,B independent given a hidden binary fact with a non-uniform prior.
    z = np.zeros((2, 2, 2))
    for y, v in enumerate(([0.75, 0.25], [0.25, 0.75])):
        z[:, :, y] = np.outer(v, v) * [7.0, 3.0][y]
    p = z[..., 1] / z.sum(-1)
    counted = additive(z[None, :, :, :])[0]
    q = counted[..., 1] / counted.sum(-1)
    contrast = float((SIG @ p.ravel()) / 4)
    ensure(abs(contrast) > 0.03 and np.max(abs(p - q)) < 1e-9, "false interaction")
    answer["independent"] = dict(
        contrast=contrast, extra=float(SIG @ (p - q).ravel() / 4)
    )
    # Legal orderings of four bars with identical price marginals and anchor.
    p = np.array([[10, 12, 10, 12], [12, 12, 10, 10], [10, 10, 8, 8], [8, 10, 8, 10]])
    q = p[[2, 3, 0, 1]]
    a = np.stack([p, q, q, p]).reshape(4, 16)
    x = (a[:, :, None] > a[:, None, :]).astype(float)[None]
    f = delta(x)
    bag = project(f)
    e = float(inner(f, f)[0])
    ensure(np.max(abs(bag)) < 1e-10 and e > 0, "process energy")
    # Common outcome, only distribution of the four bars changes.
    b = np.array([[10, 10, 10, 10]] * 4)
    a = np.stack([p, b, b, p]).reshape(4, 16)
    z = delta((a[:, :, None] > a[:, None, :]).astype(float)[None])
    invariant = project(z)
    ensure(inner(invariant, invariant)[0] > 0, "distribution")
    answer.update(order_only=e, order_only_bag=float(inner(bag, bag)[0]))
    return answer
