"""One frozen score table. All descriptors are computed on the judge's side."""

import numpy as np
from .geometry import match, LEFT, RIGHT, rank


def progress(x):
    # Piecewise linear close path, indexed by travelled distance, not elapsed bars.
    d = np.abs(np.diff(x, axis=1)).cumsum(1)
    length = d[:, -1].copy()
    d /= np.where(length > 0, length, 1)[:, None]
    sample = np.linspace(0, 1, 65)[1:]
    z = np.array(
        [np.interp(sample, np.r_[0.0, a], v) for a, v in zip(d, x, strict=True)]
    )
    return z, d, length


def board(states, ids):
    # First representative in the pre-randomized list for each of ++,+-,-+,--.
    bits = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    target = states[-len(ids) :].prod(1)
    flags = (states[ids][:, :, None, :] == bits).all(-1)
    keep = flags.any(1).all(-1) & (target != 0)
    return keep, flags.argmax(1), target


def factorial(score, design):
    keep, cols, orientation = design
    q = np.take_along_axis(score, cols, axis=1)[keep]
    t = orientation[keep]
    same = np.where((t > 0)[:, None], q[:, [0, 3]], q[:, [1, 2]])
    other = np.where((t > 0)[:, None], q[:, [1, 2]], q[:, [0, 3]])
    gap = same.mean(1) - other.mean(1)
    # Both analogues outrank both alternatives, including the opposite direction.
    strict = (same.min(1) > other.max(1) + 1e-12).astype(float)
    return gap, strict


def choose(labels, ids):
    return labels[-len(ids) :, None] & labels[ids[:, LEFT]] & labels[ids[:, RIGHT]]


def build(log, time, ids, v, o, ok):
    def nearest(x):
        return match(x, ids, cosine=False)

    n = len(ids)
    x = np.column_stack([log[:, 0, 0], log[:, :, 3]]) - log[:, 0, 0, None]
    width = np.ptp(x, axis=1)
    x = x / np.where(width > 0, width, 1)[:, None]
    z, pace, _ = progress(x)
    a = rank(nearest(z))
    direction = np.sign(x[:, -1])
    agree = (direction[ids] == direction[-n:, None]) & (direction[-n:, None] != 0)
    valid = choose(width > 0, ids)
    common = valid & agree[:, LEFT] & agree[:, RIGHT]
    amplitude = np.log(np.where(width > 0, width, 1))
    slower = rank(nearest(pace))
    larger = rank(nearest(amplitude))
    stress = common & (a * slower < 0) & (a * larger < 0)
    # Local first/second half signs. Price at the cut is shared. No thresholds.
    parts = np.column_stack([x[:, 256], x[:, -1] - x[:, 256]])
    design = board(np.sign(parts), ids)
    # Calendar features have no access to target volume or open interest.
    h = 2 * np.pi * (time % 1440) / 1440
    clock = np.hstack([np.cos(h), np.sin(h), np.diff(time, axis=1) > 1])
    activity = log[:, :, 1] - log[:, :, 2]
    activity[:, 1:] += np.abs(log[:, 1:, 0] - log[:, :-1, 3])
    u = activity.reshape(-1, 16, 32).sum(-1)
    u = np.sqrt(u / np.where(u.sum(1) > 0, u.sum(1), 1)[:, None])
    clock_score = nearest(clock)
    act = nearest(u)
    extra = {
        "clock": clock_score,
        "binned_range": act,
        "clock_shape": nearest(x),
        "halves": match(parts, ids, cosine=True),
        "pace": nearest(pace),
        "amplitude": nearest(amplitude),
    }
    # Product of the two moves is a deliberately trivial nonlinear solution.
    pair = np.sign(parts).prod(1)
    oracle = pair[-n:, None] * pair[ids]
    eligible = choose(ok, ids)
    tests = {
        "different_pace": (a, stress),
        "all_shapes": (a, valid),
        "same_sign": (a, common),
    }
    for name, t in [("volume", v), ("position", o)]:
        y = rank(nearest(t))
        tests[name] = (y, eligible)
        tests[name + "_opposed"] = (
            y,
            eligible & (y * rank(clock_score) < 0) & (y * rank(act) < 0),
        )
        tests[name + "_opposed_clock"] = (y, eligible & (y * rank(clock_score) < 0))
        tests[name + "_agree"] = (
            y,
            eligible & (y * rank(clock_score) > 0) & (y * rank(act) > 0),
        )
    return tests, design, extra, oracle
