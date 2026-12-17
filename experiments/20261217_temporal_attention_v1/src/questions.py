"""Synthetic test-only labels. Each query has two conflicting correct answers."""

import numpy as np
from .synthetic import patterns, episode, TASKS


def mixed(rng, decoupled):
    seq, drift, _ = patterns("order", rng)
    recur, _, sigma = patterns("repetition", rng)
    layout = rng.permutation(6)

    def emit(j, k):
        mu = np.repeat(drift[seq[j]], 80)
        widths = 40 + np.diff(np.r_[0, rng.integers(-7, 8, 11), 0])
        sd = np.repeat(sigma[recur[layout[k]]], widths)
        mu = np.pad(mu, 16)
        sd = np.pad(sd, 16, constant_values=1.0)
        amp = np.exp(rng.uniform(-0.9, 0.9))
        gap = rng.normal(size=512) * (rng.random(512) < 0.035)
        gap[0] = 0
        body = mu + 0.8 * rng.standard_t(6, 512) * sd
        upper, lower = rng.exponential(0.46, size=(2, 512)) * (1.0 if decoupled else sd)
        return amp * np.stack([gap, body, upper, lower], -1)

    a, b = rng.choice(6, 2, replace=False)
    return np.stack([emit(a, b)] + [emit(i, i) for i in range(6)]), np.array([a, b])


def frames(seed, n):
    rng = np.random.default_rng(seed)

    def pack(rows):
        x, y = zip(*rows)
        return np.stack(x), np.array(y).reshape(n, -1).T

    yield "mixed", pack([mixed(rng, i % 2 == 1) for i in range(n)])
    for task in TASKS:
        yield task, pack([episode(rng, task) for _ in range(n)])


def parts(v):
    # Orthogonal eigenspaces of reflection. No parameter or task enters the map.
    x = v.reshape(len(v), 512, 4)
    g, b, u, d = x.transpose(2, 0, 1)
    return (u + d) / np.sqrt(2), np.stack([g, b, (u - d) / np.sqrt(2)], -1).reshape(
        len(x), -1
    )


def bands(x):
    # Matched analytic competitors receive exactly the same demonstrations.
    g, b, u, d = x.transpose(2, 0, 1)
    shapes = []
    for n in [8, 16, 32]:
        y = (g + b).reshape(len(x), -1, n)
        if not shapes:
            shapes = [[], [], []]
        for out, s in zip(
            shapes,
            [
                y.mean(2),
                np.arcsinh(abs(b) + u + d).reshape(len(x), -1, n).mean(2),
                np.arcsinh(y.std(2)),
            ],
            strict=True,
        ):
            s = s - s.mean(1, keepdims=True)
            out.append(s / np.maximum(1e-12, np.linalg.norm(s, axis=1, keepdims=True)))
    return tuple(np.concatenate(w, 1) for w in shapes)


def cosine(v):
    x = v.reshape(-1, 7, v.shape[-1])
    x = x / np.maximum(1e-14, np.linalg.norm(x, axis=2, keepdims=True))
    return (x[:, :1] * x[:, 1:]).sum(-1)


def pick(scores, y):
    # Select one cosine from support-only margins. Same method for every query.
    if scores.ndim != 3 or scores.shape[1:] != (len(y), 6):
        raise ValueError("support")
    pos = scores[:, np.arange(len(y)), y]
    gain = ((6 * pos - scores.sum(2)) / 5).mean(1)
    return int(gain.argmax()), gain


def hit(scores, y):
    marks = scores == scores.max(1, keepdims=True)
    return marks[np.arange(len(y)), y] / marks.sum(1)


def answer(scores, truth, bank, labels):
    # Answer all questions using only support labels. Evaluation labels enter
    # after the rankings are fixed. No access to first open or to transitions.
    routes = []
    diagnostics = []
    for y in labels:
        route, gain = pick(bank[1:], y)
        routes.append(route + 1)
        diagnostics.append(gain.tolist())
    ordered = scores[routes]
    results = np.stack([hit(s, y) for s, y in zip(ordered, truth, strict=True)])
    direct = np.stack([hit(scores[0], y) for y in truth])
    return results, direct, dict(routes=routes, margins=diagnostics)
