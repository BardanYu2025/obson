"""Frozen small readouts. Every masked context answer sees one triple only."""

import numpy as np
import torch
from .synthetic import train_batch
from .questions import bands, cosine, hit, pick
from .sequence import path, process
from .relative import relative, restore


def tasks(seed, n):
    rng = np.random.default_rng(seed)
    raw = train_batch(rng, n)[1].numpy()
    rows = np.arange(n)[:, None, None]
    start = (np.arange(16) * 32)[None, :] + rng.integers(5, 24, (n, 16))
    x = raw.copy()
    x[rows, start[:, :, None] + np.arange(4), :] = 0.0
    x[rows, start[:, :, None] + 4, 0] = 0.0
    change = x[..., 0] + x[..., 1]
    left = change[rows, start[:, :, None] + np.arange(-4, 0)].sum(-1)
    right = change[rows, start[:, :, None] + np.arange(4, 8)].sum(-1)
    return x, start + 1, np.stack([np.sign(left + right), np.sign(right - left)], -1)


@torch.no_grad()
def encode(model, x):
    if model is None:
        return x
    saved = []
    for j in range(0, len(x), 16):
        a = torch.from_numpy(x[j : j + 16])
        z = model(a).numpy()
        saved.append(np.frombuffer(z.tobytes(), dtype="<f8").copy().reshape(z.shape))
    return np.concatenate(saved)


def probe(model, support, test, rolling=False):
    def one(case):
        x, where, y = case
        # Ignore the path coordinate. No access to neighbour positions or their prices.
        obs = encode(model, x)[np.arange(len(x))[:, None], where, 1:]
        return obs, y

    x, y = one(support)
    u, v = one(test)
    x = x.reshape(-1, 3)
    y = y.reshape(-1, 2)
    mu = x.mean(0)
    scale = x.std(0).clip(1e-6)
    z = (x - mu) / scale
    coef = np.linalg.solve(z.T @ z + 0.01 * len(z) * np.eye(3), z.T @ (y - y.mean(0)))
    pred = (u - mu) / scale @ coef + y.mean(0)
    if not np.isfinite(pred).all():
        raise ValueError("probe")
    hit = ((1 + np.sign(pred) * v) * 0.5).mean(1).T
    if not rolling:
        return hit
    # Retain only internal masked intervals. The same prices stay visible
    # around each query, the far ends change across 16 origins.
    raw, addr, target = test
    pre = train_batch(np.random.default_rng(155944), 64)[1].numpy()[:, -15:]
    extended = np.concatenate((pre, raw[:64]), 1)
    tracks = []
    for k in range(16):
        q = extended[:, 15 - k : 527 - k].copy()
        q[:, 0, 0] = 0.0
        pos = addr[:64, 1:-1] + k
        truth = target[:64, 1:-1]
        assert not q[np.arange(64)[:, None], pos].any()
        current, _ = one((q, pos, truth))
        z = (current - mu) / scale @ coef + y.mean(0)
        tracks.append((1 + np.sign(z) * truth) * 0.5)
    return hit, np.stack(tracks, axis=-1)


def quote_readback(inv, anchor):
    # Inverse outputs are estimates. Preserve signed floating residuals, even
    # at zero wicks and the first gap. Do not clip or repair prior to scoring.
    g, body, u, d = inv.transpose(2, 0, 1) / 10000.0
    c = np.cumsum(g + body, axis=1)
    o = c - body
    paths = np.stack([o, np.maximum(o, c) + u, np.minimum(o, c) - d, c], -1)
    with np.errstate(invalid="raise", over="raise", under="raise"):
        return anchor[:, None, None] * np.exp(paths)


@torch.no_grad()
def check(m, case):
    x = case[0]
    worst = 0
    changed = 0
    targets = []
    for i in range(0, len(x), 8):
        prices = np.round(restore(x[i : i + 8], np.full(len(x[i : i + 8]), 1.0e5)), 4)
        f = relative(prices)
        z = encode(m, f)
        inv = m.inverse(torch.from_numpy(z)).numpy()
        err = np.max(np.abs(inv - f))
        if not np.isfinite(err) or err >= 1.0e-8:
            raise ValueError("unstable inverse")
        worst = max(worst, float(err))
        y = quote_readback(inv, prices[:, 0, 0])
        changed += int((np.rint(prices * 10000) != np.rint(y * 10000)).sum())
        expected = path(torch.from_numpy(f[..., :2].sum(-1).cumsum(-1)))
        diff = path(torch.from_numpy(z[..., 0])) - expected
        targets.append(float(diff.abs().mean()))
    if changed or not np.isfinite(targets).all():
        raise ValueError("quotes")
    return dict(
        fields=x.size,
        changed=changed,
        worst_field=worst,
        read_path_mae=float(np.mean(targets)),
    )


def interval(v):
    rng = np.random.default_rng(181103)
    return [
        float(v.mean()),
        *np.quantile(rng.choice(v, (3000, len(v))).mean(1), [0.025, 0.975]).tolist(),
    ]


def score_channels(a):
    features = []
    for spread in (False, True):
        x = torch.cat(process(torch.from_numpy(a), spread), 1).numpy()
        features.extend(
            [cosine(x.reshape(len(x), -1)), *[cosine(v) for v in x.transpose(2, 0, 1)]]
        )
    return np.stack(features)


def comparison(m, support, held):
    def scores(x):
        values = x.reshape(-1, 512, 4)
        if m is None:
            return np.stack([cosine(v) for v in bands(values)])
        # Strip h before forming statistics, on a fresh copy of the saved bytes.
        coords = encode(m, values)[..., 1:].copy()
        return score_channels(coords)

    # Read the same support set with a restricted or expanded readout.
    routes = {}
    answers = {}
    modes = {"mean": 4, "both": 8} if m is not None else {"fixed": 3}
    for label, size in modes.items():
        routes[label] = []
        answers[label] = []
    for key, (x, y) in support.items():
        bank = scores(x)
        routes_here = {k: [pick(bank[:n], v)[0] for v in y] for k, n in modes.items()}
        q, truth = held[key]
        test = scores(q)
        for k, idx in routes_here.items():
            routes[k] += idx
            for j, t in zip(idx, truth, strict=True):
                answers[k].append(hit(test[j], t))
    records = {}
    for key in modes:
        v = np.stack(answers[key])
        answers[key] = v
        records[key] = dict(
            routes=routes[key],
            scores=v.mean(1).tolist(),
            joint=float((v[0] * v[1]).mean()),
            independent=float(v[1, 1::2].mean()),
        )
    return records, answers
