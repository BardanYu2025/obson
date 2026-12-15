"""Throw away every training head. Fit once on fresh unrelated parents."""

import torch
from .candles import C, twins, inputs, facts
from .model import store, read
from .training import generator, solve, update_hash
import hashlib


def segments(x, start, n):
    a, b = x[
        torch.arange(len(x))[:, None, None], start[:, :, None] + torch.arange(n)
    ].unbind(1)

    def one(v):
        top, when = v[:, :, 1].max(1)
        bottom, low = v[:, :, 2].min(1)
        mask = v[:, :, 3] > (top + bottom)[:, None] * 0.5
        ticks = torch.arange(1, n + 1)
        longest = (ticks - (ticks * ~mask).cummax(1).values).amax(1)
        return torch.stack([v[:, 0, 0], top, bottom, v[:, -1, 3]], 1), torch.stack(
            [-when, -low, longest], 1
        )

    left, y = one(a)
    right, t = one(b)
    if not torch.equal(left, right):
        raise ValueError("four prices differ")
    return (y - t).sign().double(), facts(a) - facts(b)


def simple(x):
    m = x.reshape(len(x), 64, 8, 4).mean(2).half()
    q = x.reshape(len(x), 128, 4, 4)
    fields = torch.stack(
        [q[:, :, 0, 0], q[:, :, :, 1].amax(2), q[:, :, :, 2].amin(2), q[:, :, -1, 3]], 2
    )
    compact = (20 * torch.asinh(fields / 15)).round().clamp(-127, 127).to(torch.int8)
    close = (20 * torch.asinh(x[:, :, 3] / 15)).round().clamp(-127, 127).to(torch.int8)
    return dict(
        mean8=m.float().repeat_interleave(8, 1),
        candle4=(15 * torch.sinh(compact.float() / 20)).repeat_interleave(4, 1),
        close=15 * torch.sinh(close.float() / 20).unsqueeze(-1).expand(-1, -1, 4),
    )


def pair(z, a, n):
    left, right = read(z, a, n).unbind(1)
    return left - right


def questions(m, s):
    tables = {}
    digest = hashlib.sha256()

    def push(key, v):
        tables.setdefault(key, []).append(v)

    g = generator(C["panel_seed"])
    for size in [C["bank"], C["evaluation"]]:
        for i in range(size // 32):
            n = C["test_lengths"][i % len(C["test_lengths"])]
            x, start = twins(g, 32, n)
            update_hash(digest, dict(x=x, start=start, n=n))
            y, f = segments(x[:, 1:], start, n)
            push("target", y)
            push("facts", f)
            push("address", torch.cat([start, torch.full_like(start[:, :1], n)], 1))
            old = x[:, :512] - x[:, :1, :1]
            now = x[:, 1:] - x[:, 1:2, :1]
            u = m.writer(inputs(torch.cat([now, old])), s["level"])
            for k, z in simple(now).items():
                push(k, pair(z, start, n))
            for k in C["stores"]:
                new, prev = store(u, k).chunk(2)
                push(k, pair(new, start, n))
                push(k + "_wrong", pair(new.roll(16, 0), start, n))
                push(k + "_prev", pair(prev, start + 1, n))
    return {k: torch.cat(v) for k, v in tables.items()}, digest.hexdigest()


def fresh(bank, y):
    use = y != 0
    x = bank[use].double()
    scale = x.std(0)
    scale[scale < 1e-7] = 1.0
    return solve(x / scale, y[use].double()) / scale


def sign(v):
    return (v.sign() * (v.abs() > 1e-8)).double()


def score(tables):
    b = C["bank"]
    output = {"address": tables["address"][b:], "target": tables["target"][b:]}
    for k in ["mean8", "candle4", "close", "facts", *C["stores"]]:
        for j, f in enumerate(C["fields"]):
            y = tables["target"][:, j]
            w = fresh(tables[k][:b], y[:b])
            for suffix in ["", "_wrong", "_prev"] if k in C["stores"] else [""]:
                pred = sign(tables[k + suffix][b:].double() @ w)
                output[k + suffix + "_" + f] = pred
    return {k: v.numpy() for k, v in output.items()}


def headless(m, s):
    t, sha = questions(m, s)
    return score(t), sha
