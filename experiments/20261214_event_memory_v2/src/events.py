"""Dense single-row supervision from past prices. No cross-sample labels or distances."""

import math

import torch
from torch.nn import functional as F

from .geometry import LEVELS, STORE, normalized, segments

BARRIERS = (0.20, 0.35, 0.50, 0.65, 0.80)
SNAPS = 16
CHANNELS = 2 * len(BARRIERS)
TRACK = 64
DURATIONS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56)
HEAD = (
    TRACK * 2,
    SNAPS * CHANNELS * 2,
    SNAPS * CHANNELS * 3,
    SNAPS * CHANNELS * 2,
    2 * len(DURATIONS),
    8 * CHANNELS,
)


def record(mask, hit):
    """[batch,bar,side x level]. Counters run across checkpoints without fictitious resets."""
    n = mask.size(1)
    if n % SNAPS or mask.shape != hit.shape:
        raise ValueError("Invalid time axis")
    chunk = n // SNAPS
    t = torch.arange(1, n + 1, device=mask.device, dtype=torch.int32)[None, :, None]
    # The start of the interval counts as a visit if already inside.
    entered = mask & ~F.pad(mask[:, :-1], (0, 0, 1, 0))
    age = t - (t * (~mask)).cummax(1).values
    longest = age.cummax(1).values
    count = entered.cumsum(1, dtype=torch.int32)
    first_hit = torch.where(hit, t, n + 1).cummin(1).values
    first_close = torch.where(mask, t, n + 1).cummin(1).values

    def end(a):
        return a[:, chunk - 1 :: chunk].float()

    def fraction(a):
        return a.float().unflatten(1, (SNAPS, chunk)).mean(2)

    def clock(a):
        k = end(a)
        return torch.where(k <= n, (k - 1) / n + 0.5, -0.5)

    def span(a):
        return torch.log1p(end(a)) / math.log1p(n)

    def pack(*args):
        return torch.stack(args, -1).flatten(1)

    return (
        pack(clock(first_hit), clock(first_close)),
        pack(fraction(mask), span(age), span(longest)),
        pack(span(count), fraction(entered) * min(chunk, 4)),
    )


@torch.no_grad()
def describe(seg):
    v, width = normalized(seg)
    n = seg.size(1)
    _, hi, lo, c = v[:, :, :4].unbind(-1)
    # Reversing the price axis maps lower contacts to upper contacts.
    q = c.new_tensor(BARRIERS)
    valid = (width > 0)[:, None, None]

    def sides(u, d):
        return torch.cat([u[..., None] >= q, (1 - d[..., None]) >= q], -1) & valid

    first, dwell, revisits = record(sides(c, c), sides(hi, lo))
    # Sample every position when n<=64. Longer windows use 64 chronological endpoints.
    end = ((torch.arange(TRACK, device=seg.device) + 1) * n - 1) // TRACK
    path = c[:, end]
    changes = F.pad(path.diff(dim=1), (1, 0))
    trail = torch.stack([path, torch.tanh(6 * changes)], -1).flatten(1).float()
    return trail, first, dwell, revisits


def sustained(paths):
    # Highest floor sustained for k consecutive closes. The negative path gives the opposite direction.
    # Use a power-of-two range-minimum table. Two overlapping blocks cover any duration exactly.
    n = paths.size(1)
    levels = [torch.stack([paths, -paths], -1)]
    for power in range(1, n.bit_length()):
        jump = 1 << (power - 1)
        levels.append(torch.minimum(levels[-1][:, :-jump], levels[-1][:, jump:]))
    out = []
    for u in DURATIONS:
        length = (u * n + 63) // 64
        power = length.bit_length() - 1
        offset = length - (1 << power)
        values = levels[power]
        if offset:
            values = torch.minimum(values[:, :-offset], values[:, offset:])
        out.append(values.amax(1))
    return torch.cat(out, dim=1).float()


def episodes(seg):
    # Ordered runs of closes beyond a level, invariant to moving an intact run through idle bars.
    v, width = normalized(seg)
    c = v[:, :, 3]
    levels = c.new_tensor(BARRIERS)
    active = (
        torch.cat([c[..., None] >= levels, (1 - c[..., None]) >= levels], -1)
        & (width > 0)[:, None, None]
    )
    entered = active & ~F.pad(active[:, :-1], (0, 0, 1, 0))
    number = entered.cumsum(1, dtype=torch.int32)
    total = active.sum(1).clamp_min(1)

    def fraction(k):
        return ((number == k) & active).sum(1) / total

    # Slots counted from either end can refer to the same visit. They share one loss budget.
    return torch.stack(
        [fraction(k) for k in range(1, 5)]
        + [fraction(number[:, -1:] - j) for j in range(4)],
        -1,
    ).flatten(1)


@torch.no_grad()
def interval_targets(seg):
    # The second view subtracts only a linear ramp. All four quotes move equally.
    seg = seg.double()
    n = seg.size(1)
    k = n // 16
    slope = (seg[:, -k:, 3].mean(1) - seg[:, :k, 3].mean(1)) / (n - k)
    step = torch.arange(n, device=seg.device, dtype=seg.dtype)
    residual = seg - slope[:, None, None] * step[None, :, None]
    both = describe(torch.cat((seg, residual), 0))
    span = seg[:, :, 1].amax(1) - seg[:, :, 2].amin(1)
    mean = seg[:, :k, 3].mean(1, keepdim=True)
    raw = (seg[:, :, 3] - mean) / span.clamp_min(1e-8)[:, None]
    trend = mean + slope[:, None] * (step[None, :] - (k - 1) * 0.5)
    off = (seg[:, :, 3] - trend) / span.clamp_min(1e-8)[:, None]
    envelope = torch.cat([sustained(raw), sustained(off)], dim=1)
    runs = torch.cat([episodes(seg), episodes(residual)], 1)
    return tuple(torch.cat(v.chunk(2, 0), dim=1) for v in both) + (envelope, runs)


@torch.no_grad()
def targets(x):
    rows = [interval_targets(segments(x, n)) for n in LEVELS]

    def join(values):
        return torch.cat([v.reshape(len(x), -1, v.size(1)) for v in values], dim=1)[
            :, STORE
        ]

    return tuple(join(fields) for fields in zip(*rows, strict=True))


def response_error(pred, truth):
    """Individual fidelity plus observed variation in the same question across examples."""
    q = pred - pred.mean(0, keepdim=True)
    p = truth - truth.mean(0, keepdim=True)
    v = p.square().mean(0)
    eps = 0.05**2
    corr = (p * q).mean(0) / ((v + eps) * (q.square().mean(0) + eps)).sqrt()
    return 0.5 * (pred - truth).square().mean((0, -1)) + 0.5 * (
        v / (v + eps) * (1 - corr)
    ).mean(-1)


def change_error(a, b, u, v):
    """A and B outputs from the same linear map. Its bias cancels exactly in real arithmetic."""
    return (
        ((a - b) - (u - v)).square().mean(-1) / ((u - v).square().mean(-1) + 0.01)
    ).mean(0)


def answer_error(pred, truth):
    # First all A, then all corresponding B, within one native period.
    return 0.7 * response_error(pred, truth) + 0.3 * change_error(
        *pred.chunk(2, 0), *truth.chunk(2, 0)
    )


def event_terms(readout, z, x, sizes):
    # One linear map from a single shape row. Same price task across samples, never pairwise distance targets.
    guess = readout(z[..., :192].float()).split([2 * w for w in HEAD], dim=-1)
    if len(z) != 2 * sum(sizes):
        raise ValueError("Incomplete logical batch")

    def grouped(t):
        a, b = t.chunk(2, 0)
        return [v.flatten(0, 1) for v in torch.stack((a, b)).split(sizes, dim=1)]

    result = []
    for i, (y, t) in enumerate(zip(guess, targets(x), strict=True)):
        criterion = answer_error if i == len(HEAD) - 1 else response_error
        errors = sum(
            criterion(v, u) * len(v) / len(z)
            for v, u in zip(grouped(y), grouped(t), strict=True)
        )
        result.append(0.5 * errors[-4:].mean() + 0.5 * errors[:-4].mean())
    return torch.stack(result)
