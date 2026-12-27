"""Read only the requested rows. No labels are passed to the score extractor."""

import numpy as np
from .questions import choose, variant, facts


def relative(q):
    x = 1e4 * np.log(q / q[:, :1, :1])
    d = (x[..., 1] - x[..., 2]).sum(1) + abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    return x / np.where(d > 0, d / 512.0, 1)[:, None, None]


def locate(scores, addr):
    # High and low scores both increase with price. Reject unresolved extrema.
    s = scores.reshape(-1, 64, 8, 2)[np.arange(len(addr))[:, None], addr]
    vals = s * [1, -1]
    best = vals.argmax(2)
    unique = (vals == vals.max(2, keepdims=True)).sum(2) == 1
    return np.sign(best[..., 0] - best[..., 1]) * unique.all(-1)


def count4(truth, guess):
    # [mother, 4, 2] with the two queried facts always in chronological order.
    valid = np.all(truth != 0, axis=2)
    if not valid.all():
        raise ValueError("ineligible question")
    good = truth == guess
    relation = truth.prod(2) == guess.prod(2)
    return dict(
        mothers=len(truth),
        early=int(good[..., 0].sum()),
        late=int(good[..., 1].sum()),
        relation=int(relation.sum()),
        all_four=int(relation.all(1).sum()),
        strict=int(good.all((1, 2)).sum()),
    )


def quartet(q, read):
    ids, addr = choose(q)
    if not len(ids):
        return {}
    x = q[ids]
    truth = []
    predictions = {}
    for j in range(4):
        chart = variant(x, addr, j)
        truth.append(facts(chart, addr))
        for key, score in read(chart).items():
            predictions.setdefault(key, []).append(locate(score, addr))
    target = np.stack(truth, 1)
    return {k: count4(target, np.stack(v, 1)) for k, v in predictions.items()}


def grid(s, n):
    # A, B describe earlier history. C, D describe two more recent intervals.
    def levels(a):
        return (a * [1, -1]).max(axis=1)

    early = np.stack([levels(s[:, :n]), levels(s[:, 128 - n : 128])], 1)
    recent = np.stack([levels(s[:, 384 : 384 + n]), levels(s[:, -n:])], 1)
    return np.sign(recent[:, :, None] - early[:, None])


def context(q, readings):
    result = {}
    for n in (8, 32, 64):
        target = grid(q[..., 1:3], n)
        baseline = grid(np.repeat(q[..., 3:], 2, axis=2), n)
        pred = {k: grid(s, n) for k, s in readings.items()}
        for j, f in enumerate(("high", "low")):
            # Last interval held fixed. Each past reference asks a separate question.
            y = target[..., j]
            keep = y[:, 1, 0] * y[:, 1, 1] < 0
            difficult = keep & (baseline[:, 1, 0, j] * baseline[:, 1, 1, j] >= 0)
            exact = {k: (v[:, 1, :, j] == y[:, 1]).all(1) for k, v in pred.items()}
            # Stronger test. Both history and recent inputs must matter on the same chart.
            four = (y != 0).all((1, 2)) & (abs(y.sum((1, 2))) == 2)
            hit = {k: (v[..., j] == y).all((1, 2)) for k, v in pred.items()}
            result[f"{n}_{f}"] = dict(
                pairs=int(keep.sum()),
                close_no_flip=int(difficult.sum()),
                positive_first=int((keep & (y[:, 1, 0] > 0)).sum()),
                both={k: int((keep & g).sum()) for k, g in exact.items()},
                hard_both={k: int((difficult & g).sum()) for k, g in exact.items()},
                grids=int(four.sum()),
                one_positive=int((four & (y.sum((1, 2)) < 0)).sum()),
                grid_hit={k: int((four & g).sum()) for k, g in hit.items()},
            )
    return result


def merge(a, b):
    for key, value in b.items():
        if isinstance(value, dict):
            merge(a.setdefault(key, {}), value)
        else:
            a[key] = a.get(key, 0) + value
    return a


def write(path, doc):
    import json

    with open(path, "x") as dst:
        json.dump(doc, dst, ensure_ascii=False, indent=2, allow_nan=False)
        dst.write("\n")
