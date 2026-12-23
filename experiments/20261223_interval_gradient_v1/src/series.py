"""Integer lattice in synthetic log-bp, OHLC order. No external inputs."""

import torch
from .identity import CFG

N = CFG["n"]


def walks(key, b):
    r = torch.Generator().manual_seed(key)

    def draw(k):
        return torch.randint(k, (b, N), generator=r)

    inc = (draw(3) - 1) + (draw(7) == 0) * (draw(3) - 1)
    c = inc.cumsum(1)
    o = torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], 1)
    o[:, 1:] += ((draw(3) - 1) * (draw(5) == 0))[:, 1:]
    high = torch.maximum(o, c) + draw(3)
    low = torch.minimum(o, c) - draw(3)
    return torch.stack([o, high, low, c], 2).float()


def special(key, b, held, all_corners):
    # Training pairs have equal parity, transfer pairs different parity.
    x = walks(key, b)
    r = torch.Generator().manual_seed(key + 100000000)

    def choose(k):
        return torch.randint(k, (b,), generator=r)

    i = choose(N // 2)
    j = N // 2 + 2 * choose(N // 4) + (i % 2 + int(held)) % 2
    # Flip the full synthetic walk for a symmetric lower-edge question.
    sides = choose(2)
    flags = torch.arange(4)[None, :].expand(b, 4) if all_corners else choose(4)[:, None]
    row = torch.arange(b)[:, None]
    col = torch.arange(flags.shape[1])[None, :]
    t = x[:, None].repeat(1, flags.shape[1], 1, 1)
    ceiling = x[:, :, 1].amax(-1, keepdim=True)
    t[row, col, i[:, None], 1] = ceiling + 1 + 2 * (flags // 2)
    t[row, col, j[:, None], 1] = ceiling + 1 + 2 * (flags % 2)
    if all_corners:
        other = t.clone()
        other[row, col, j[:, None], 2] = x[:, :, 2].amin(-1, keepdim=True) - 3
        t = torch.cat([t, other], 1)
    t = torch.where(sides[:, None, None, None].bool(), -t[:, :, :, [0, 2, 1, 3]], t)
    return t.flatten(0, 1), sides, i, j


def batch(seed, step):
    assert 1 <= step <= CFG["steps"]
    k = seed * 10000 + 2 * step
    b = CFG["batch"] // 2
    return torch.cat([walks(k, b), special(k + 1, b, False, False)[0]])


def deltas(x, length):
    # [batch, addresses, upper/lower]; each address includes two adjacent halves.
    h = length // 2
    a = torch.stack([x[:, :, 1], -x[:, :, 2]], 2).unfold(1, h, h).amax(-1)
    return (a[:, :-1] - a[:, 1:]).clamp_min(0)


def targets(x, spans):
    return torch.cat([deltas(x, span).flatten(1) for span in spans], 1)


def probes(x):
    # Two fixed spans withheld at all training positions. Use ALL integral starts.
    ys = []
    for length in CFG["unseen"]:
        h = length // 2
        v = torch.stack([x[:, :, 1], -x[:, :, 2]], 2).unfold(1, h, 1).amax(-1)
        ys.append((v[:, :-h] - v[:, h:]).clamp_min(0).flatten(1))
    return torch.cat(ys, 1)


def order(x):
    h = x[:, :, 1]
    low = x[:, :, 2]
    good = ((h == h.amax(1, keepdim=True)).sum(1) == 1) & (
        (low == low.amin(1, keepdim=True)).sum(1) == 1
    )
    a, b = h.argmax(1), low.argmin(1)
    return (b - a).sign().float(), good & (a != b)
