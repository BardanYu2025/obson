"""Deterministic paired arithmetic in the original training split. Cross-moments estimated on early pairs only, no neural execution."""

from functools import lru_cache
import numpy as np
from base import ensure


def letters(z):
    n, w, _ = z.shape
    a = z.reshape(n, 5, w // 5, 4)
    return (np.sign(a[:, :, -1, 3] - a[:, :, 0, 0]) + 1).astype(int)


def number(u):
    return u @ (3 ** np.arange(u.shape[1] - 1, -1, -1))


@lru_cache(None)
def projector(m):
    # Uniform reference over all ternary words. Do not assume this is the observed law.
    u = np.indices((3,) * m).reshape(m, -1).T
    n = len(u)
    ensure(np.array_equal(number(u), np.arange(n)), "word indexing")
    matching = (u[:, None, :] == u[None, :, :]).sum(2)
    additive = (1 + 3 * matching - m) / n
    bag = number(np.sort(u, axis=1))
    invariant = (bag[:, None] == bag[None, :]) / np.bincount(bag)[bag, None]
    proj = (np.eye(n) - invariant) @ (np.eye(n) - additive)
    ensure(
        np.max(abs(proj @ proj - proj)) < 1e-10 and np.max(abs(proj - proj.T)) < 1e-10,
        "order decomposition",
    )
    return proj


def norm(x):
    x = x.reshape(len(x), -1)
    v = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(v > 0, v, 1.0)


def block_features(z, span, inner):
    # shape [pair,choice,minute,4], all fields already in opening offsets
    n, _, w, _ = z.shape
    v = z.reshape(-1, w, 4)
    s = letters(v)
    if inner:
        width = w // 5
        v = v[:, width:-width]
        s = s[:, 1:-1]
    o, h, low, c = v.transpose(2, 0, 1)
    run = h.max(1) - low.min(1)
    total = (h - low).sum(1)
    jump = abs(o[:, 1:] - c[:, :-1]).sum(1)
    activity = np.column_stack((run, total, jump, abs(c - o).sum(1))).astype(float)
    # R is visible before the comparison. No cross-record units are pooled.
    r = np.repeat(span, 2)[:, None]
    rel = np.divide(
        activity, activity + r, out=np.zeros_like(activity), where=activity + r > 0
    )
    counts = np.stack([(s == k).mean(1) for k in range(3)], axis=1)
    counts = np.column_stack((counts, (h == low).mean(1)))
    bar = norm(
        np.column_stack((h.max(1) - o[:, 0], low.min(1) - o[:, 0], c[:, -1] - o[:, 0]))
    )
    base = norm(np.column_stack((np.ones(len(v)), rel, counts, bar)))
    position = norm(v - v.mean(axis=1, keepdims=True))
    together = projector(s.shape[1])[number(s)]
    return tuple(u.reshape(n, 2, -1) for u in (base, position, together))


def parts(x, y, span, inner=False):
    # Frobenius norm of each dyad <= 1. The reference coordinate systems are fixed.
    f = block_features(x, span, inner)
    g = block_features(y, span, inner)

    def dif(t):
        return (t[:, 0] - t[:, 1]) * 0.5

    return [(dif(a), dif(b)) for a, b in zip(f, g)]


def moment(fg, prior):
    a, b = fg
    ensure(
        np.linalg.norm(a, axis=1).max() < 1 + 1e-10
        and np.linalg.norm(b, axis=1).max() < 1 + 1e-10,
        "bounded vectors",
    )
    weight = 1 / (1 + np.exp(prior))
    return ((a.T * weight) @ b) / len(a)


def evaluate(h, fg):
    a, b = fg
    return 4 * ((a @ h) * b).sum(1)


def gain(s):
    return 1 - np.logaddexp(0.0, -s) / np.log(2.0)


def references(f):
    # One analytic step per new space; matched same-stage repetitions on the existing spaces.
    a, p, j = f
    base = moment(a, 0.0)
    u = evaluate(base, a)
    again = moment(a, u)
    pos = moment(p, u)
    r = u + evaluate(pos, p)
    ctrl = moment(p, r)
    ctrl_a = moment(a, r)
    joint = moment(j, r)
    return base, again, pos, ctrl, ctrl_a, joint


def apply(ref, f):
    base, again, pos, ctrl, ctrl_a, joint = ref
    a, p, j = f
    u = evaluate(base, a)
    second = evaluate(again, a)
    loc = evaluate(pos, p)
    r = u + loc
    h = evaluate(joint, j)
    s = r + h

    def win(z):
        return (z > 1e-12).astype(float) + 0.5 * (abs(z) <= 1e-12)

    return dict(
        simple=gain(u),
        position=gain(r),
        all=gain(s),
        position_add=gain(r) - gain(u),
        position_control=gain(r) - gain(u + second),
        extra=gain(s) - gain(r),
        vs_repeat=gain(s) - gain(r + evaluate(ctrl, p)),
        vs_base=gain(s) - gain(r + evaluate(ctrl_a, a)),
        slope_joint=h / ((1.0 + np.exp(r)) * np.log(2.0)),
        win=win(s),
        win_simple=win(u),
        win_position=win(r),
        changed=((r * s) < 0).astype(float),
        ties=(abs(s) <= 1e-12).astype(float),
    )


def shared(m):
    sym = (m + m.T) / 2
    val, vec = np.linalg.eigh(sym)
    return (vec * np.maximum(val, 0)) @ vec.T


def geometry_scores(ref, f):
    # Same feature map on both roles vs unrestricted frozen cross-moment.
    a, p, j = (ref[i] for i in (0, 2, 5))
    g0, g1, g2 = f
    u = evaluate(a, g0)
    v = evaluate(p, g1)
    h = evaluate(j, g2)
    s0 = evaluate(shared(a), g0)
    s1 = evaluate(shared(p), g1)
    s2 = evaluate(shared(j), g2)
    return dict(
        shared_all=gain(s0 + s1 + s2),
        shared_basic=gain(s0),
        shared_price=gain(u + s1) - gain(u),
        shared_order=gain(u + v + s2) - gain(u + v),
        beyond_shared=gain(u + v + h) - gain(s0 + s1 + s2),
        beyond_order_shared=gain(u + v + h) - gain(u + v + s2),
    )
