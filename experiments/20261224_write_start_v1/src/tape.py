import os
import torch

N = int(os.environ.get("BABEL_SYNTH_N", "64"))
assert N in (64, 512)


def walk(size, gen):
    # Some persistence, some reversals, separate one-bar jumps and zero bodies.
    def r(low, high):
        return torch.randint(low, high + 1, (size, N), generator=gen)

    drift = torch.randint(-1, 2, (size, N // 4), generator=gen).repeat_interleave(4, 1)
    body = r(-2, 2) + drift
    gap = r(-2, 2) * (r(0, 7) == 0)
    gap[:, 0] = 0
    close = (gap + body).cumsum(1)
    op = close - body
    hi = torch.maximum(op, close) + r(0, 4)
    lo = torch.minimum(op, close) - r(0, 4)
    return torch.stack((op, hi, lo, close), -1).float()


def scale(x):
    # x [...,n,4]. Identical in each quartet by construction.
    r = (x[..., 1] - x[..., 2]).sum(-1)
    g = (x[..., 1:, 0] - x[..., :-1, 3]).abs().sum(-1)
    return torch.where(r + g > 0, (r + g) / N, 1.0)


def direct_loss(pred, x):
    err = pred - x
    return (err.abs().sum() + (err[..., 1:] - err[..., :1]).abs().sum()) / (
        len(x) * (7 * N - 1)
    )
