"""Exact counterexample. The 16 coarsened candles do not identify the order question."""

import torch
from quiz import CLASSES, order
from paths import tape
from network import fold


def collisions(n, seed):
    q = tape(n, seed).reshape(n, 4, 8, 4)
    gen = torch.Generator().manual_seed(seed + 20000)
    flip = torch.randint(0, 2, (n, 1, 3, 1), generator=gen) * 2 - 1
    signs = CLASSES[None, None] * flip * torch.tensor([1, 1, -1])[None, :, None, None]
    where = torch.randint(0, 4, (n, 4), generator=gen) * 2
    a = torch.arange(n)[:, None]
    h = torch.arange(4)
    hi = q[..., 1].amax(2) + 3
    lo = q[..., 2].amin(2) - 3
    grid = q[:, None].repeat(1, 9, 1, 1, 1)
    for i, si in enumerate(signs.reshape(n, 9, 4).unbind(1)):
        # Both bars get legal wicks. Swap which of the two reaches the extreme first.
        for off in (0, 1):
            second = (si == (-1 if off == 0 else 1)).double()
            grid[a, i, h, where + off, 1] = hi - second * 2
            grid[a, i, h, where + off, 2] = lo + (1 - second) * 2
    if not torch.equal(order(grid), signs.reshape(n, 9, 4)):
        raise ValueError("collision order invalid")
    grid = grid.reshape(n * 9, 32, 4)
    coarse = fold(grid).view(n, 9, 16, 4)
    if not torch.equal(coarse, coarse[:, :1].expand_as(coarse)):
        raise ValueError("changes in coarse quote")
    # Exact same scale per episode. Use the original canonical log-price transformation.
    # Sum of log ranges and gaps is unchanged by permuting the two highs or two lows.
    from paths import raw

    x = raw(grid)
    coarse = fold(x).view(n, 9, 16, 4)
    if not torch.equal(coarse, coarse[:, :1].expand_as(coarse)):
        raise ValueError("scaled values differ")
    return x
