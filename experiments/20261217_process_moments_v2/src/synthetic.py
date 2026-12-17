"""No taxonomy or episode labels are supplied to training."""

import numpy as np
import torch


def observations(rng, drift, sigma):
    # Valid log basis point fields. Unknown market scale and bar noise,
    # occasional jumps, asymmetric wicks. No product or clock token.
    noise = rng.standard_t(6, drift.shape) * 0.80
    body = drift + sigma * noise
    gap = (rng.random(body.shape) < 0.035) * rng.normal(size=body.shape) * sigma
    u, low = rng.exponential(0.46, size=(2, *body.shape)) * sigma
    return np.stack([gap, body, u, low], -1)


def train_batch(rng, n):
    # Vary speed continuously. Neither class nor regime boundaries are targets.
    knots = int(rng.integers(5, 24))
    t = np.linspace(0, knots - 1, 513)

    def curve():
        return np.stack(
            [np.interp(t, np.arange(knots), row) for row in rng.normal(size=(n, knots))]
        )

    vol = np.exp(rng.uniform(-0.8, 0.8, (n, 1)) + 0.62 * curve())
    path = observations(rng, 0.70 * vol * curve(), vol)
    prev = path[:, :512].copy()
    now = path[:, 1:].copy()
    prev[:, 0, 0] = 0
    now[:, 0, 0] = 0
    choices = rng.integers(2, size=64)
    shared = rng.permutation(64) < 32
    noise = rng.normal(size=now.shape)
    return tuple(torch.from_numpy(a) for a in (prev, now, choices, shared, noise))


TASKS = ("order", "duration", "repetition")


def patterns(task, rng):
    if task == "order":
        # Six distinct paths through the same six phase types.
        rows = set()
        while len(rows) < 6:
            rows.add(tuple(rng.permutation(6)))
        return (
            np.asarray(sorted(rows)),
            np.array([-1.0, -0.65, -0.25, 0.25, 0.65, 1.0]),
            np.ones(6),
        )
    if task == "duration":
        # Two high and two low periods, identical total occupancy, different
        # longest high spell (6..11 out of 24). No change in mean drift.
        return (
            np.array(
                [[1] * k + [0] * 6 + [1] * (12 - k) + [0] * 6 for k in range(6, 12)]
            ),
            np.array([-0.60, 0.60]),
            np.ones(2),
        )
    if task == "repetition":
        # One to six visits, same number of quiet and active units, no drift.
        rows = []
        for k in range(1, 7):
            runs = np.array_split(np.arange(6), k)
            rows.append(sum(([1] * len(v) + [0] * len(v) for v in runs), []))
        return np.array(rows), np.zeros(2), np.array([0.60, 1.65])
    raise ValueError(task)


def episode(rng, task):
    layouts, mu, sigma = patterns(task, rng)

    # One independent draw for the question and another for the entire bank.
    # Every candidate uses exactly the same bank bars, reordered. First/last
    # context fixed as well. Segment durations jitter independently in each draw.
    def draw():
        n = layouts.shape[1]
        side = 16
        counts = np.bincount(layouts[0])
        width = (512 - 2 * side) // n
        assert width * n == 512 - 2 * side
        amp = np.exp(rng.uniform(-0.9, 0.9))

        def segment(length, k):
            a = 0.0 if k is None else mu[k]
            s = 1.0 if k is None else sigma[k]
            return observations(rng, np.full(length, a * amp), np.full(length, s * amp))

        head, tail = segment(side, None), segment(side, None)
        head[0, 0] = 0
        parts = {}
        for k, count in enumerate(counts):
            # Preserve exact total length for each phase type.
            lengths = width + np.diff(
                np.r_[0, rng.integers(-width // 4, width // 4 + 1, count - 1), 0]
            )
            parts[k] = [segment(int(v), k) for v in lengths]

        def arrange(row):
            used = np.zeros_like(counts)
            seq = [head]
            for k in row:
                seq.append(parts[k][used[k]])
                used[k] += 1
            return np.concatenate(seq + [tail])

        return np.stack([arrange(row) for row in layouts])

    label = int(rng.integers(6))
    candidates = draw()
    question = draw()[label]
    return np.concatenate([question[None], candidates]), label


def test_sets(count):
    rng = np.random.default_rng(4913136)
    for task in TASKS:
        examples = [episode(rng, task) for _ in range(count)]
        x, y = zip(*examples)
        yield task, np.stack(x), np.asarray(y)
