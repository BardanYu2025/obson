"""Questions only depend on observed closes. Ties are neither above nor below."""

import numpy as np
import torch
from torch.nn import functional as F
from .candles import C, random_path


def tensor_batch(g, n):
    path = random_path(g, n, 513)
    return path[:, :512].contiguous(), path[:, 1:].contiguous()


def training_facts(x):
    # A mark at i means an uninterrupted excursion just reached length k at i.
    c = x[:, :, 3]
    past = c[:, :-1]
    mask = torch.stack([past > c[:, -1:], past < c[:, -1:]], 2)
    tick = torch.arange(1, c.shape[1])[None, :, None]
    age = tick - (tick * ~mask).cummax(1).values
    marks = (age[:, :, :, None] == torch.tensor(C["scales"])).flatten(2).float()
    counts = marks.sum(1)
    longest = age.amax(1).float() / len(tick[0])
    time = mask.float().mean(1)
    down = (past.cummax(1).values - past).amax(1)
    up = (past - past.cummin(1).values).amax(1)
    y = torch.cat(
        [torch.log1p(counts), longest, time, torch.stack([down, up], 1).log1p() / 4], 1
    )
    return marks, y


def entries(c, r, n):
    mask = c > r[:, None]
    start = mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0)))
    ok = start[:, : len(c[0]) - n + 1].copy()
    for j in range(1, n):
        ok &= mask[:, j : j + ok.shape[1]]
    return ok.sum(1).astype(float)


def revision(old, now, k):
    # Compare exactly the same 510 bars, excluding both reference closes.
    c = old[:, 1:-1]
    if not np.array_equal(c, now[:, :-2]):
        raise ValueError("not aligned")
    return entries(c, now[:, -1], k) - entries(c, old[:, -1], k)


def structure(c):
    # First high vs first low, maximum stay above midrange and number of episodes.
    a = c[:, -97:]
    mid = 0.5 * (a.max(1) + a.min(1))
    inside = a > mid[:, None]
    idx = np.arange(1, a.shape[1] + 1)
    longest = (idx - np.maximum.accumulate(idx * ~inside, axis=1)).max(1)
    return np.stack(
        [np.sign(a.argmin(1) - a.argmax(1)), longest, entries(a, mid, 1)], 1
    )


def pairing(m, x, idx):
    a = x[:, 32:96, 3]
    b = x[:, 320:384, 3]
    key, card = m.cards(torch.stack([a, b], 1), idx % 4)
    score = ((key[:, 0] - key[:, 1]) * (card[:, 0] - card[:, 1])).sum(-1)
    return F.softplus(-score / 0.1).mean(), score


def losses(m, old, now, idx):
    x = torch.cat([old, now])
    h, s, local, f, p = m(x)
    from .net import features

    t = features(x)
    truth = x - x[:, :1, :1]
    codes = s.flatten(1)
    # Reconstruction gradients are carried by the summary as well as rounded inversion.
    coarse = truth[:, :, 3].reshape(len(x), 16, 32).mean(-1) / 24
    chart = F.smooth_l1_loss(m.coarse(codes), coarse)
    replay = F.smooth_l1_loss(f, t) + F.smooth_l1_loss(p, truth)
    marks, y = training_facts(x)
    logits = m.events(local[:, :-1])
    atoms = F.binary_cross_entropy_with_logits(
        logits, marks, pos_weight=x.new_full((8,), 22.0)
    )
    history = F.smooth_l1_loss(m.process(codes), y)

    def change(v):
        return v[len(old) :] - v[: len(old)]

    change_h = F.smooth_l1_loss(m.delta_h(change(h)), change(t))
    change_s = F.smooth_l1_loss(
        m.delta_s(change(codes) * 8.0), change(marks.sum(1)) / 3.0
    )
    pairs, score = pairing(m, now, idx)
    terms = torch.stack([chart, replay, atoms, history, change_h, change_s, pairs])
    w = x.new_tensor([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25])
    return terms @ w / w.sum(), terms, score
