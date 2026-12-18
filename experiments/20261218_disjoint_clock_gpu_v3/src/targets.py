import numpy as np

from .address import turn_source
from .challenge import edge_truth
from .panel import quote
from .questions import OBS, TURN, contrast, fields, synthetic


def pair_inputs(x):
    # [parent, side, 576, 4]. Remove the incoming gap of each new start.
    a = x[:, :, OBS[:, None] + np.arange(512), :].copy()
    a[:, :, :, 0, 0] = 0
    return a.reshape(-1, 512, 4)


def pair_question(p, bars, rows):
    x = np.stack([fields(bars, p, rows, j, 576, 0) for j in (0, 1)], axis=1)
    return x


def questions(bars, p):
    arrays = {"edge": edge_truth(bars, p)}
    for side, rows in [(0, p["single"]), (0, p["opposite"]), (1, p["opposite"])]:
        # Compare truth in unscaled log bp to keep price ties independent of training scales.
        q = quote(bars, rows[:, side] + 1, 512)
        close = q[:, :, 3]
        sign = np.sign(close[:, 31:] - close[:, :-31]).astype("i1")
        if rows is p["single"]:
            arrays["far"] = sign[:, :225]
            arrays["regions"] = sign
            arrays["profile"] = contrast(1.0e4 * np.log(q[:, :, 1] / q[:, :, 2]))
            ranges = 1e4 * np.log(q[:, :, 1] / q[:, :, 2])
            arrays["bands"] = np.stack(
                [contrast(ranges[:, j : j + 256]) for j in (0, 128, 256)], 1
            )
            arrays["activity"] = np.log(q[:, :, 1] / q[:, :, 2]).mean(1)
        elif side == 0:
            other = sign
        else:
            arrays["opposed"] = np.where(sign * other < 0, other, 0)
            arrays["opposite_ties"] = (sign * other == 0).sum(1)
    rows = p["turn"]
    y, kind = turn_source(bars, rows)
    arrays.update(turn=y, kind=kind)
    q = bars["x"][rows[:, 0, None, None] + TURN[None, :, None] + np.arange(-1, 2), :4]
    ticks = np.abs(np.diff(np.rint(q[..., 3] * 10000), axis=-1))
    small = np.zeros_like(y, dtype=bool)
    for prod in np.unique(rows[:, 2]):
        ix = rows[:, 2] == prod
        positive = ticks[ix][ticks[ix] > 0]
        if len(positive):
            small[ix] = (ticks[ix] == positive.min()).any(-1)
    jump = np.max(np.abs(1e4 * np.log(q[:, :, 1:, 0] / q[:, :, :-1, 3])), axis=-1)
    arrays.update(small=small, jump=jump >= 3 * p["scale"][rows[:, 2], None])
    arrays["pair"] = p["labels"]
    arrays["pulse"] = synthetic()[2]
    return arrays
