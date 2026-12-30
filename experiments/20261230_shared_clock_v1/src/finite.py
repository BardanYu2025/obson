"""Finite artificial tapes only. No external inputs, checkpoints or market fitting."""

import json
import sys
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from market import verify

STEPS = 3072


def candles(signs, size):
    t = np.arange(9)
    wave = np.sin(np.pi * t / 8)
    wave[[0, -1]] = 0
    a = (signs * size)[..., None] * wave
    o, c = a[..., :-1], a[..., 1:]
    return np.stack([o, np.maximum(o, c), np.minimum(o, c), c], axis=-1).reshape(
        len(a), 256
    )


def build():
    return nn.Sequential(
        nn.Linear(256, 128),
        nn.SiLU(),
        nn.Linear(128, 32),
        nn.Linear(32, 128),
        nn.SiLU(),
        nn.Linear(128, 256),
    )


def digest(arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def worlds(seed, split, n):
    pool = 2 * ((np.arange(16)[:, None] >> np.arange(4)) % 2) - 1
    pool = pool[pool.prod(1) == split]
    rng = np.random.default_rng(seed)
    # Two dates, two products. Only the latent coupling is shared on the same date.
    j = rng.integers(0, len(pool), size=n)
    ids = np.column_stack([j, (j + rng.integers(1, len(pool), size=n)) % len(pool)])
    first = rng.choice([-1, 1], size=(n, 2, 2, 4))
    second = pool[ids][:, None] * first
    return np.concatenate((first, second), axis=-1), rng.uniform(
        0.7, 1.3, size=(n, 2, 2, 8)
    )


def data(s, a):
    # For these closed, symmetric waves T is exactly a sign change.
    sign = np.repeat(np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]]), 4, axis=-1)
    return torch.tensor(
        candles(
            (s[..., None, :] * sign).reshape(-1, 8),
            np.broadcast_to(a[..., None, :], (*a.shape[:-1], 4, 8)).reshape(-1, 8),
        ),
        dtype=torch.float32,
    )


def difference(v):
    return ((v[:, 0, 0] - v[:, 0, 1]) * (v[:, 1, 0] - v[:, 1, 1])).sum(-1)


def sim(c):
    z = normalize(c).reshape(-1, 2, 2, 4, 32)
    natural = z[:, :, :, 0]
    cross = (z[:, :, :, 0] - z[:, :, :, 1] - z[:, :, :, 2] + z[:, :, :, 3]) * 0.25
    # One visible natural candidate, four queries. Alternate roles without updating on labels.
    scores = []
    for i in (0, 1):
        q, y = cross[:, i], natural[:, 1 - i]
        scores.append(((q[:, 0] - q[:, 1]) * (y[:, 0] - y[:, 1])).sum(-1))
    return difference(natural), torch.stack(scores), difference(cross)


def pairing(d):
    return ((torch.sign(torch.where(d.abs() < 1e-7, 0.0, d)) + 1) / 2).mean().item()


def audit(model):
    s, a = worlds(19504, -1, 2048)
    values = []
    with torch.no_grad():
        for i in range(0, len(s), 128):
            x = data(s[i : i + 128], a[i : i + 128])
            c = model[:3](x)
            d, k, r = sim(c)
            # Every fourth row is natural, read independently, raw OHLC only.
            price = model[3:](c[::4].clone())
            err = (x[::4] - price).abs()
            peak = price.reshape(-1, 8, 8, 4)[:, :, 3, 3]
            hit = (
                (peak.sign() == x[::4].reshape(-1, 8, 8, 4)[:, :, 3, 3].sign())
                .float()
                .mean()
            )
            values.append(
                [pairing(d), pairing(k), pairing(r), err.mean().item(), hit.item()]
            )
    w = torch.tensor(s * a, dtype=torch.float32)
    base = normalize(w)
    m = base[:, 0] @ base[:, 1].transpose(1, 2)
    v = m**2
    exact = torch.tensor(s[:, :, :, :4] * s[:, :, :, 4:], dtype=torch.float32)
    return dict(
        **dict(
            zip(
                ("native", "single_candidate", "both_interactions", "mae", "peak_sign"),
                np.mean(values, axis=0).tolist(),
            )
        ),
        raw=pairing(difference(base)),
        square=pairing(v[:, 0, 0] + v[:, 1, 1] - v[:, 1, 0] - v[:, 0, 1]),
        formula=pairing(difference(exact)),
    )


def run(seed, arm):
    torch.manual_seed(seed)
    m = build()
    s, a = worlds(seed, 1, STEPS * 16)
    init = digest([p.detach().numpy() for p in m.parameters()])
    address = digest([s, a])
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.001)
    curve = {"0": audit(m)}
    for i in range(STEPS):
        x = data(s[i * 16 : (i + 1) * 16], a[i * 16 : (i + 1) * 16])
        opt.zero_grad(set_to_none=True)
        c = m[:3](x)
        price = (m[3:](c) - x).square().mean()
        plain, paired, _ = sim(c)
        direct = torch.sigmoid(-4 * plain).square().mean()
        joint = torch.sigmoid(-4 * paired).square().mean()
        loss = price + 0.03 * (
            (arm == "direct") * direct + (arm == "interaction") * joint
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if i + 1 in (256, 1024, STEPS):
            curve[str(i + 1)] = audit(m)
    return dict(init=init, schedule=address, curve=curve)


def matrix():
    code = verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = {}
    for seed in (1951, 1952):
        arms = {}
        for group in ("price", "direct", "interaction"):
            arms[group] = run(seed, group)
            print(seed, group, "synthetic complete", flush=True)
        for k in ("init", "schedule"):
            if len({v[k] for v in arms.values()}) != 1:
                raise ValueError(k)
        a, b, c = [v["curve"][str(STEPS)] for v in arms.values()]
        gain = c["single_candidate"] - a["single_candidate"]
        passed = (
            c["mae"] <= 0.03
            and c["mae"] - a["mae"] <= 0.01
            and c["peak_sign"] >= 0.99
            and gain >= 0.05
            and c["single_candidate"] >= 0.65
            and c["single_candidate"] >= c["square"] - 0.02
            and c["single_candidate"] >= b["single_candidate"] - 0.02
        )
        out[seed] = dict(arms=arms, gain=gain, passed=passed)
    return dict(
        release=code,
        synthetic_only=True,
        rows=out,
        passed=all(a["passed"] for a in out.values()),
    )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        json.dump(matrix(), f, indent=2, allow_nan=False)
        f.write("\n")
