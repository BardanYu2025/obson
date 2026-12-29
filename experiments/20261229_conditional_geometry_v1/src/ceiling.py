"""No network. A single static ranking is evaluated against several requested attributes."""

import json
import sys
from pathlib import Path
import numpy as np
from checks import ROOT, seal
from panels import windows
from order import fact


def limit(y):
    # y = +1 left wins, -1 right wins, 0 no unequivocal answer.
    p = (y > 0).sum(1)
    m = (y < 0).sum(1)
    valid = p + m
    group = valid >= 2
    switch = (p * m) > 0
    return dict(
        items=int(valid.sum()),
        rows=int((valid > 0).sum()),
        multiple=int(group.sum()),
        conflict=int(switch.sum()),
        conflict_rows_among_multiple=float(switch.sum() / max(group.sum(), 1)),
        tied_free_upper=float(np.maximum(p, m).sum() / max(valid.sum(), 1)),
        multi_item_upper=float(
            np.maximum(p, m)[group].sum() / max(valid[group].sum(), 1)
        ),
    )


def choices(values, t):
    a, b, c = values[t].T
    return np.where(b * c < 0, a * b, 0)


def fixed(calendar):
    prod, start, end = calendar
    t = (
        np.random.default_rng(17117)
        .permutation(len(prod))[: len(prod) // 3 * 3]
        .reshape(-1, 3)
    )
    t = np.take_along_axis(t, np.argsort(-end[t], axis=1), axis=1)
    p = np.sort(prod[t], axis=1)
    i, j, k = t.T
    use = (
        (p[:, 0] != p[:, 1])
        & (p[:, 1] != p[:, 2])
        & (start[i] > end[j])
        & (start[j] > end[k])
    )
    return t[use]


def challenge(x, t):
    keys, net = [], []
    for n in [96, 192, 384]:
        q = x[:, -n:].reshape(len(x), 2, n // 2, 4)
        bow = np.sign(2 * q.mean((2, 3)) - q[:, :, 0, 0] - q[:, :, -1, 3])
        net.append(
            (
                np.sign(q[t[:, 1], :, -1, 3] - q[t[:, 1], :, 0, 0])
                == np.sign(q[t[:, 2], :, -1, 3] - q[t[:, 2], :, 0, 0])
            ).all(1)
        )
        keys.append(choices(fact(x, n), t))
        keys.append(choices(bow.prod(1), t))
    y = np.stack(keys, 1)
    same = np.stack(net, 1)
    assert np.unique(t).size == t.size
    return dict(
        triples=len(t),
        orders=limit(y[:, ::2]),
        shape=limit(y[:, 1::2]),
        both=limit(y),
        same_orders=limit(y[:, ::2] * same),
        orders_by_pair=[limit(y[:, j]) for j in [[0, 2], [2, 4], [0, 4]]],
    )


if __name__ == "__main__":
    sig = seal()
    _, rows = windows(Path(sys.argv[1]))
    res = dict(release=sig)
    for name, row in zip(("early", "late"), rows, strict=True):
        res[name] = challenge(row["log"], fixed(row["calendar"]))
    with (ROOT / "runs/ceiling.json").open("x") as f:
        json.dump(res, f, indent=2, allow_nan=False)
