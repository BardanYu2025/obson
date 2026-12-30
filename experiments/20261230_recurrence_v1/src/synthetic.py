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
from relation import gram, edges

STEPS = 3072
BS = 64
ARMS = ("price", "square", "joint")


def universe(parity):
    ids = np.arange(256)
    states = 2 * ((ids[:, None] >> np.arange(8)) % 2) - 1
    return states[states.prod(1) == parity].astype(float)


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


def setup(seed):
    torch.manual_seed(seed)
    model = build()
    rng = np.random.default_rng(seed)
    idx = rng.integers(128, size=(STEPS, BS))
    amp = rng.uniform(0.7, 1.3, size=(STEPS, BS, 8))
    return model, idx, amp


def digest(arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def relation(s):
    # Every artificial segment is one hump. Its unit, detrended midpoint has this Gram.
    return edges(gram(s[..., None]))


def objective(model, x, w, target, arm):
    code = model[:3](x)
    pred = model[3:](code)
    natural, mirror = normalize(code).chunk(2)
    p = normalize(w)
    local = p @ p.T
    even = (natural + mirror) @ natural.T
    odd = (natural - mirror) @ natural.T
    # Both halves include diagonal energy, with the same coefficient.
    price = (pred - x).square().mean()
    oriented = (odd - local).square().mean()
    square = (even - local.square()).square().mean()
    joint = (even - target @ target.T).square().mean()
    loss = price + 0.5 * (
        (arm != "price") * oriented
        + (arm == "square") * square
        + (arm == "joint") * joint
    )
    return loss, torch.stack((price, oriented, square, joint))


def evaluate(model):
    s = universe(-1)
    amp = np.random.default_rng(19406).uniform(0.7, 1.3, size=(len(s), 8))
    x = torch.tensor(
        np.concatenate([candles(s, amp), candles(-s, amp)]), dtype=torch.float32
    )
    with torch.no_grad():
        codes = model[:3](x).numpy().copy()
        # Copy a single, independent code for the price decoder.
        pred = model[3:](torch.from_numpy(codes[: len(s)].copy())).numpy()
    x = x.numpy()[: len(s)]
    codes /= np.maximum(np.linalg.norm(codes, axis=-1, keepdims=True), 1e-12)
    z, r = np.split(codes, 2)
    # Never match a sign word or its global mirror. The natural candidate is used once.
    mask = np.abs(s @ s.T) < 8

    def agreement(score, key):
        ans = key @ key.T
        i, j = np.triu_indices(len(s), 1)
        eligible = mask[:, i] & mask[:, j] & (abs(ans[:, i] - ans[:, j]) > 1e-8)
        diff = (score[:, i] - score[:, j]) * np.sign(ans[:, i] - ans[:, j])
        return float(
            np.mean(
                0.5
                + 0.5 * np.where(abs(diff[eligible]) < 1e-7, 0, np.sign(diff[eligible]))
            )
        )

    # A downstream question about adjacent recurrence only, never a separate label.
    word = s[:, 1:] * s[:, :-1]
    w = s * amp
    v = w / np.linalg.norm(w, axis=1, keepdims=True)
    e = (z + r) @ z.T
    return dict(
        mae=float(np.abs(x - pred).mean()),
        p99=float(np.quantile(np.abs(x - pred), 0.99)),
        sign=float(np.mean(np.sign(pred.reshape(-1, 8, 8, 4)[:, :, 3, 3]) == s)),
        repeat=agreement(e, word),
        geometry=agreement(e, relation(s)),
        plain=agreement(z @ z.T, word),
        odd=agreement((z - r) @ z.T, s),
        raw=agreement(v @ v.T, word),
        raw_squared=agreement((v @ v.T) ** 2, word),
        hand_joint=agreement(relation(s) @ relation(s).T, word),
        exact_product=agreement(word @ word.T, word),
    )


def run(seed, arm):
    model, idx, amp = setup(seed)
    identity = digest([x.detach().numpy() for x in model.parameters()])
    schedule = digest([idx, amp])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    s = universe(1)
    teacher = torch.as_tensor(relation(s), dtype=torch.float32)
    curve = {"0": evaluate(model)}
    for step in range(STEPS):
        i = idx[step]
        a = amp[step]
        x = torch.as_tensor(
            np.concatenate([candles(s[i], a), candles(-s[i], a)]), dtype=torch.float32
        )
        w = torch.tensor(s[i] * a, dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        loss, parts = objective(model, x, w, teacher[i], arm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step + 1 in (256, 1024, STEPS):
            curve[str(step + 1)] = dict(
                **evaluate(model), last_batch=parts.detach().tolist()
            )
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        initial=identity,
        schedule=schedule,
        curve=curve,
    )


def matrix():
    code = verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = {}
    for seed in (1941, 1942):
        a = {}
        for name in ARMS:
            a[name] = run(seed, name)
            print("artificial only", seed, name, "complete", flush=True)
        for k in ("initial", "schedule", "parameters"):
            if len({v[k] for v in a.values()}) != 1:
                raise ValueError("mismatched " + k)
        final = {k: v["curve"][str(STEPS)] for k, v in a.items()}
        f = final["joint"]
        gain = f["repeat"] - final["price"]["repeat"]
        penalty = f["mae"] - final["price"]["mae"]
        passed = (
            f["mae"] <= 0.03
            and penalty <= 0.01
            and f["sign"] >= 0.99
            and gain >= 0.05
            and f["repeat"] >= 0.60
            and f["repeat"] >= final["square"]["repeat"] - 0.02
            and f["geometry"] >= 0.80
        )
        rows[seed] = dict(arms=a, gain=gain, mae_cost=penalty, passed=bool(passed))
    return dict(
        release=code,
        artificial_only=True,
        steps=STEPS,
        rows=rows,
        passed=all(x["passed"] for x in rows.values()),
    )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        json.dump(matrix(), out, indent=2, allow_nan=False)
        out.write("\n")
