"""Ideal table experiment. No neural network or market data in this entry."""

import json
import numpy as np
import torch
from checks import seal, ensure

N, K, PROBE = 32, 4, 24


def walk(size, seed):
    g = torch.Generator().manual_seed(seed)

    def r(low, high):
        return torch.randint(low, high + 1, (size, N), generator=g)

    drift = torch.randint(-1, 2, (size, 8), generator=g).repeat_interleave(4, 1)
    body = r(-2, 2) + drift
    gap = r(-2, 2) * (r(0, 7) == 0)
    gap[:, 0] = 0
    c = (gap + body).cumsum(1)
    o = c - body
    h = torch.maximum(o, c) + r(0, 4)
    low = torch.minimum(o, c) - r(0, 4)
    return torch.stack([o, h, low, c], -1).float()


def label(x):
    # Never used for the encoder, scale calibration or supervised head.
    c = x[:, -PROBE:].reshape(len(x), 2 * K, -1, 4)
    a = c[:, :K, :, 1].amax(-1).unsqueeze(-1)
    low = c[:, K:, :, 2].amin(-1).unsqueeze(1)
    h = c[:, K:, :, 1].amax(-1).unsqueeze(1)
    return ((a > low) & (a < h)).float() - ((a < low) | (a > h)).float()


def cp(x):
    return x.detach().double().numpy()


def probe(train, test, y, t):
    # Single fixed linear fit for all 16 columns; tie=0 is a valid third value in regression.
    train, test, y, t = map(cp, (train, test, y, t))
    xmean = train.mean(0)
    train = train - xmean
    gram = train.T @ train
    avg = y.mean(0)
    fit = np.linalg.solve(
        gram + np.eye(len(gram)) * np.trace(gram) * 0.001 / len(gram),
        train.T @ (y - avg).reshape(len(y), -1),
    )
    logit = ((test - xmean) @ fit).reshape(t.shape) + avg
    decision = np.sign(logit)
    yes, no = t > 0, t < 0
    ba = float(((decision[yes] > 0).mean() + (decision[no] < 0).mean()) / 2)

    def board(g):
        f = g.astype(np.int64)
        return (f * f.transpose(0, 2, 1)).sum((1, 2)) // 2

    flip = yes.astype(np.int64) @ no.transpose(0, 2, 1)
    correct = (yes & (decision > 0)).astype(np.int64) @ (no & (decision < 0)).transpose(
        0, 2, 1
    )
    count = board(flip)
    mask = count > 0
    ensure(bool(mask.any()), "no boards")
    return dict(
        balanced=ba,
        board_all=float((board(correct)[mask] / count[mask]).mean()),
        boards=int(count.sum()),
        parents=int(mask.sum()),
        positive=int(yes.sum()),
        negative=int(no.sum()),
        ties=int((t == 0).sum()),
    )


def exact(rows):
    q = cp(rows)
    s = ((q[..., 1] - q[..., 2]).sum(1) + np.abs(q[:, 1:, 0] - q[:, :-1, 3]).sum(1)) / N
    x = q / np.where(s > 0, s, 1.0)[:, None, None]
    result = {"raw": x.reshape(len(x), -1)}
    for n in (16, 24, 32):
        u = x[:, -n:].reshape(len(x), 8, -1, 4)
        v = u.reshape(len(x), 8, -1)
        d = np.abs(v[:, :4, None, :, None] - v[:, None, 4:, None, :]).mean((-2, -1))
        p = u.mean(-1)
        h = p - p.mean(-1, keepdims=True)
        t = h[:, :4] @ h[:, 4:].transpose(0, 2, 1) / h.shape[-1]
        result[str(n)] = np.stack([d, t], axis=1).reshape(len(x), -1)
    return result


def run(seed):
    a, b = [walk(4096, seed + c) for c in (30000, 40000)]
    y, t = label(a), label(b)
    one, two = exact(a), exact(b)
    # Each family has the same mean squared column norm on probe-fit examples only.
    for name in one:
        center = one[name].mean(0)
        unit = np.std(one[name] - center, axis=0)
        for data in (one, two):
            data[name] = (data[name] - center) / np.where(unit > 0, unit, 1)

    def ask(keys):
        train, test = [
            torch.from_numpy(np.concatenate([w[k] for k in keys], axis=1))
            for w in (one, two)
        ]
        return dict(width=train.shape[1], **probe(train, test, y, t))

    return dict(
        seed=seed,
        base=ask(["raw"]),
        old=ask(["raw", "16", "32"]),
        short_aligned=ask(["raw", "16", "24"]),
        long_aligned=ask(["raw", "24", "32"]),
        all_three=ask(["raw", "16", "24", "32"]),
    )


if __name__ == "__main__":
    stamp = seal()
    torch.set_num_threads(1)
    print(
        json.dumps(
            dict(release=stamp, results=[run(k) for k in (1811, 1812, 1813, 1814)]),
            indent=2,
            allow_nan=False,
        )
    )
