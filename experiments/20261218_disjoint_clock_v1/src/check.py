"""Held-out synthetic evaluation. No quote or real model passed into this file."""

import numpy as np
import torch
from torch.nn import functional as F

from .core import Memory, N, basis, crop, price
from .stream import pair

POSITIONS = np.arange(94, 479, 64)
SHIFTS = np.array([0, 1, 7, 8, 15, 16, 31, 32, 33, 34, 47, 48, 62, 63])
CENTERS = [0, 2, 4, 6, 8, 10, 12]
COUNT = 384


def turn(uv):
    return np.where(uv[..., 0] * uv[..., 1] < 0, np.sign(uv[..., 0]), 0)


def events(x):
    return turn(np.stack([x[..., :-1], x[..., 1:]], -1))


def counts(y, p):
    # p: [n, 14, 7] two endpoints per pair. Include non-turns in precision.
    a, b = p[:, CENTERS], p[:, np.add(CENTERS, 1)]

    def measure(sign):
        correct = (a == sign) & (b == sign) & (y[:, None, :] == sign)
        den = (y == sign).sum(1) * len(CENTERS) + ((a == sign) | (b == sign)).sum(
            (1, 2)
        )
        return np.stack([correct.sum((1, 2)), den], -1)

    return np.stack([measure(s) for s in (1, -1)], 1)


def fscore(c):
    a = c.sum(axis=-3)
    return (2 * a[..., 0] / np.maximum(a[..., 1], 1)).mean(-1)


def signal(x):
    return torch.stack([price(x)[..., 0], x[..., 1].abs() + x[..., 2] + x[..., 3]], -1)


def convert(x):
    return torch.as_tensor(x, dtype=torch.float32)


def regime(seed=97281, irregular=False):
    # Same envelope, independent innovations. All decoys are rotations of
    # exactly the same independent realization. No reverse tuning on real prices.
    rng = np.random.default_rng(seed)
    n = 768
    latent = rng.normal(size=(n, 16))
    sigma = np.exp(0.12 * latent.repeat(32, axis=1))

    if irregular:
        # Each parent has independently located, unequal-length episodes.
        for i in range(n):
            sizes = rng.multinomial(512 - 16 * 8, [1 / 16] * 16) + 8
            sigma[i] = np.roll(
                np.exp(0.12 * np.repeat(latent[i], sizes)), rng.integers(512)
            )

    def path():
        u = rng.standard_t(6, size=(n, 512)) * sigma
        g = 0.3 * rng.normal(size=u.shape) * (rng.random(u.shape) < 0.05)
        a, b = rng.exponential(0.5, size=(2, n, 512)) * sigma
        return np.stack([g, u - g, a, b], -1)

    x, y = path(), path()
    # Retain the same OHLC shapes. Equalize all eight possible start gaps.
    for t in (x, y):
        t[:, ::64, 0] = 0
    candidates = np.stack([np.roll(y, 64 * j, axis=1) for j in range(8)], 1)
    return convert(np.concatenate([x, candidates.reshape(-1, 512, 4)]))


def retrieval(z):
    q = F.normalize(z.flatten(1), dim=1)
    a, b = q[:768], q[768:].reshape(768, 8, -1)
    scores = torch.einsum("ni,nji->nj", a, b)
    # Every candidate participates in the comparison. Ties get fractional credit.
    best = scores == scores.amax(dim=1, keepdim=True)
    return (best[:, 0] / best.sum(1)).numpy()


def dataset():
    rng = np.random.default_rng(19347)
    x = pair(rng, COUNT, True, 576)[0]
    # Keep exact ties visible (and avoid gap/body cancellation artifacts on them).
    flat = rng.random(x.shape[:2]) < 0.12
    x[flat, :2] = 0
    one = crop(convert(x[:, :512]))
    double = np.repeat(x[:, None], 2, axis=1)
    pos = np.resize(POSITIONS, COUNT)
    amp = np.sqrt(np.mean((x[:, :512, 0] + x[:, :512, 1]) ** 2, 1)) * 2
    for j in range(2):
        double[np.arange(COUNT), :, pos + j, 0] = 0
        double[np.arange(COUNT), :, pos + j, 1] = (
            amp[:, None] * (1 - 2 * j) * np.array([1, -1])
        )
    grid = np.concatenate([x[:, k : k + 512] for k in SHIFTS])
    twins = np.concatenate(
        [double[:, :, k : k + 512].reshape(-1, 512, 4) for k in [32, 33]]
    )
    calibration = crop(convert(pair(rng, 256, False, 512)[0]))
    return one, crop(convert(grid)), crop(convert(twins)), pos, calibration, regime()


def compare(y, z, span):
    if span == 31:
        c = y.cumsum(1)
        a = (c[:, 31:256] - c[:, :225]).sign()
        c = z.cumsum(1)
        b = (c[:, 31:256] - c[:, :225]).sign()
    else:

        def contrast(x):
            w = x.unfold(1, 47, 1).mean(-1)
            return (w[:, :81] - w[:, 129:210]).sign()

        a, b = contrast(y), contrast(z)
    return (((a == b) & (a != 0)).sum(1) / (a != 0).sum(1).clamp(min=1)).numpy()


def ridge(train, labels, x):
    # Shared by positions, never fit on the scored paths.
    t = train.flatten(0, 1).double()
    y = labels.flatten(0, 1).double()
    mu, sd = t.mean(0), t.std(0).clamp_min(1e-6)
    t = (t - mu) / sd
    w = torch.linalg.solve(
        t.T @ t + 0.003 * len(t) * torch.eye(t.size(1)), t.T @ (y - y.mean(0))
    )
    return ((x.double() - mu) / sd) @ w + y.mean(0)


def via(z):
    raw = z.half().numpy().tobytes()
    assert len(raw) == len(z) * 2048
    return torch.from_numpy(
        np.frombuffer(raw, dtype="<f2").astype("f4").reshape(len(z), 1024)
    )


def assess(one, r, v, out, pulse, pos):
    truth = signal(one)
    direction = compare(truth[..., 0], r, 31)
    amplitude = compare(truth[..., 1], v, 47)
    y = events(truth[..., 0].numpy())[:, POSITIONS]
    labels = events(out.numpy().reshape(len(SHIFTS), COUNT, 512))
    z = np.stack(
        [labels[i, :, POSITIONS - shift].T for i, shift in enumerate(SHIFTS)], 1
    )
    both = counts(y, z)
    wrong = counts(y, np.roll(z, 1, axis=0))
    p = events(pulse.numpy().reshape(2, COUNT, 2, 512))
    slab = np.stack(
        [p[j, np.arange(COUNT), :, pos - shift] for j, shift in enumerate([32, 33])],
        0,
    )
    hits = (slab == np.array([1, -1])).all((0, 2))
    assert both.shape == (COUNT, 2, 2) and hits.shape == (COUNT,)
    s = {
        "direction": float(direction.mean()),
        "amplitude": float(amplitude.mean()),
        "stable": float(fscore(both)),
        "mismatch": float(fscore(wrong)),
        "four": int(hits.sum()),
        "single": float(
            ((z == y[:, None, :]) & (y[:, None, :] != 0)).sum()
            / ((y != 0).sum() * len(SHIFTS))
        ),
        "false_nonturn": float(
            ((z != 0) & (y[:, None, :] == 0)).sum() / ((y == 0).sum() * len(SHIFTS))
        ),
        "rmse": float((truth[..., 0] - r).square().mean().sqrt()),
    }
    return s, {
        "direction": direction,
        "amplitude": amplitude,
        "stable": both,
        "wrong": wrong,
        "hits": hits,
    }


@torch.no_grad()
def evaluate(model: Memory, roll, data):
    model.eval()
    one, grid, twins, pos, calib, process = data

    def encode(x):
        return torch.cat(
            [
                via(model.encode(a, torch.ones_like(a[..., 0], dtype=torch.bool), roll))
                for a in x.split(64)
            ]
        )

    z = encode(one)
    pred, _, at = model.read(z)
    labels = signal(calib)
    calibrate = encode(calib)
    _, _, cat = model.read(calibrate)
    v = (pred[..., 0] - pred[..., 1]).abs() + pred[..., 2] + pred[..., 3]
    result, raw = assess(
        one, pred[..., 0], v, encode(grid)[:, :512], encode(twins)[:, :512], pos
    )
    for key, use_detail in [("joint", True), ("structure", False)]:
        a, b = cat, at
        if use_detail:
            a = torch.cat([a, calibrate[:, :512, None]], -1)
            b = torch.cat([b, z[:, :512, None]], -1)
        p = ridge(a, labels, b)
        for j, (name, k) in enumerate([("direction", 31), ("amplitude", 47)]):
            hit = compare(signal(one)[..., j], p[..., j], k)
            raw[key + "_" + name] = hit
            result[key + "_" + name] = float(hit.mean())
    geo = encode(process)[:, 512:].reshape(-1, 64, 8)[:, 1:]
    raw["process"] = retrieval(geo)
    result["process"] = float(raw["process"].mean())
    # Score with previously unseen unequal episode lengths as a separate test.
    alt = encode(regime(81077, True))[:, 512:].reshape(-1, 64, 8)[:, 1:]
    raw["irregular"] = retrieval(alt)
    result["irregular"] = float(raw["irregular"].mean())
    # Independent probe only. Never substitute for the direct cosine.
    proc_latent = model.q @ encode(process)[:, 512:].reshape(-1, 64, 8)
    y = ridge(cat, labels, proc_latent)[..., 1]
    raw["decoded_range"] = retrieval(y - y.mean(1, keepdim=True))
    result["decoded_range"] = float(raw["decoded_range"].mean())
    return result, raw


def fixed(data):
    one, grid, twins, pos, _, process = data
    out = {}
    q = torch.cat([basis(), torch.zeros(512, 192)], 1).float()
    t = torch.arange(N).double() + 0.5
    q[:, 64:] = (torch.pi / N * t[:, None] * torch.arange(64, 256)).cos() / 16

    def low(x):
        return (x @ q) @ q.T

    for name, fun in [("low256", low), ("half", lambda x: x.half().float())]:
        r, v = signal(one).unbind(-1)
        out[name] = assess(
            one,
            fun(r),
            fun(v),
            fun(price(grid)[..., 0]),
            fun(price(twins)[..., 0]),
            pos,
        )[0]
    y = signal(process)
    fixed_scores = {}
    for k in (0, 1):
        x = y[..., k]
        fixed_scores[["raw_return", "raw_range"][k]] = retrieval(
            x - x.mean(1, keepdim=True)
        )
        fixed_scores[["low_return", "low_range"][k]] = retrieval(x @ q[:, 1:64])
    v = y[..., 1].reshape(len(y), 16, 32).mean(2)
    fixed_scores["range32"] = retrieval(v - v.mean(1, keepdim=True))
    out["process"] = {k: float(v.mean()) for k, v in fixed_scores.items()}
    v = signal(regime(81077, True))[..., 1].reshape(len(y), 16, 32).mean(2)
    out["irregular_range32"] = float(retrieval(v - v.mean(1, keepdim=True)).mean())
    return out, fixed_scores
