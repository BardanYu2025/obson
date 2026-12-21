"""Generated integer OHLC differences only. No market files or weights."""

from types import SimpleNamespace
import numpy as np
import torch
from .identity import CFG
from .data import clear, digest

C = CFG["screen"]


def prices(seed, n, t=512):
    # Piecewise trends, reversals, occasional gaps, a noisy tail and current shock.
    r = np.random.default_rng(seed)
    side = n * 2
    direction = r.choice([-1, 1], (side, 1))
    drift = direction * r.choice([12, 23, 41], (side, 1))
    pos = np.arange(t)
    at = r.integers(90, t - 70, (side, 1))
    trend = drift * np.where((pos >= at) & (r.random((side, 1)) < 0.55), -1, 1)
    local = r.choice([-18, 0, 18], (side, t // 32 + 1))[:, pos // 32]
    g = r.integers(-75, 76, (side, t)) * (r.random((side, t)) < 0.035)
    g[:, 0] = 0
    d = trend + local + r.integers(-52, 53, (side, t)) + g
    # Shocks distributed along the entire path, terminal one certain.
    event = r.random((side, t)) < 0.032
    event[:, -1] = True
    d += event * (r.integers(-355, 356, (side, t)) + np.sign(trend) * 75)
    u = np.maximum(g - d, 0) + r.integers(0, 100, (side, t))
    low = np.maximum(d - g, 0) + r.integers(0, 100, (side, t))
    return np.stack((d, g, u, low), -1).astype("i4")


def calibration_data():
    # Same screen preflight for all policies and all three subsequent interventions.
    q = np.empty((5726, 2, 735, 4), dtype="i4")
    for i in range(0, len(q), 80):
        v = q[i : i + 80]
        v[:] = prices(200000 + i, len(v), 735).reshape(v.shape)
    return SimpleNamespace(q=q)


def inputs(seed, n, stage, scene, twins=False):
    x = torch.from_numpy(prices(seed, n)).float()
    rng = np.random.default_rng(900000 + seed)
    width = [4, 8, 16, 32][stage % 4]
    cut = torch.tensor(rng.integers(1, 512 // width - 1, n)).repeat_interleave(2)
    suffix = torch.tensor(rng.integers(2, 513, n)).repeat_interleave(2)
    t = torch.arange(512)[None]
    seen = t // width != cut[:, None]
    valid = t >= 512 - suffix[:, None]
    if scene == "noise" and stage >= C["interval"]:
        # Independent hidden sign. Net displacement is random; other three mask labels constant.
        sign = torch.tensor(rng.choice([-1.0, 1.0], len(x))).float()
        x[~seen] = x.new_tensor([0.0, 0.0, 150.0, 150.0])
        x[:, :, 0] = torch.where(seen, x[:, :, 0], sign[:, None] * 120)
        if twins:
            opposite = x.clone()
            opposite[:, :, 0] *= torch.where(seen, 1, -1)
            x = torch.cat([x, opposite])
            seen, valid = seen.repeat(2, 1), valid.repeat(2, 1)
            a, b = clear(x, seen).chunk(2)
            assert torch.equal(a, b)
    assert (x[:, :, 2] >= torch.relu(x[:, :, 1] - x[:, :, 0])).all()
    assert (x[:, :, 3] >= torch.relu(x[:, :, 0] - x[:, :, 1])).all()
    return x, clear(x, valid), valid, seen


def batches(scene, which):
    seed, n = {
        "train": (10000, C["batch_pairs"]),
        "fit": (30000, C["fit_pairs"]),
        "test": (50000, C["test_pairs"]),
    }[which]
    for j in range(C["interval"] * C["epochs"] if which == "train" else n // 16):
        yield inputs(
            seed + j,
            n if which == "train" else 16,
            j if which == "train" else j + 64,
            scene,
            which == "test",
        )


def tape(scene):
    items = list(batches(scene, "train"))
    import hashlib

    h = hashlib.sha256()
    for b in items:
        for x in b:
            h.update(digest(x.numpy()).encode())
    return items, h.hexdigest()
