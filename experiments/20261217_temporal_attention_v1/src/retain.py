"""Preserved pricing and independent example checks on the new state."""

import numpy as np
import torch
from .lift import reflection
from .relative import relative, restore
from .questions import parts, bands, cosine, answer
from .synthetic import TASKS

SUPPORT = 32
TEST = 384


@torch.no_grad()
def score_batch(x, memory):
    if memory is None:
        a = np.arcsinh(x).reshape(len(x), -1)
        baseline = bands(x)
        return dict(
            raw=np.stack([cosine(a), *map(cosine, parts(a))]),
            bands=np.stack(
                [cosine(np.concatenate(baseline, 1)), *map(cosine, baseline)]
            ),
        )
    chunks = []
    for start in range(0, len(x), 32):
        v = torch.from_numpy(x[start : start + 32])
        z = memory(v)
        back = memory.inverse(z)
        if (
            not torch.isfinite(z).all()
            or not torch.isfinite(back).all()
            or (back - v).abs().max() >= 1e-8
        ):
            raise ArithmeticError("irreversible")
        # Retrieval crosses a single byte string per example. No frozen activations.
        a = np.frombuffer(z.numpy().tobytes(), dtype="<f8").reshape(-1, 2048)
        chunks.append(a)
    saved = np.concatenate(chunks)
    return dict(model=np.stack([cosine(saved), *map(cosine, parts(saved))]))


def evaluate(support, exam, model=None):
    results = {}
    for k in support:
        sx, sy = support[k]
        qx, qy = exam[k]
        bank = score_batch(sx.reshape(-1, 512, 4), model)
        replies = score_batch(qx.reshape(-1, 512, 4), model)
        for m, scores in replies.items():
            scores_cond, direct, explain = answer(scores, qy, bank[m], sy)
            results.setdefault(m, {})[k] = (scores_cond, direct, explain)
    return results


def values(log, cond=True):
    idx = 0 if cond else 1
    main = log["mixed"][idx]
    return np.vstack([main, *[log[k][idx] for k in TASKS]])


def stats(log):
    scores = values(log)
    return dict(
        conditioned=scores.mean(1).tolist(),
        direct=values(log, False).mean(1).tolist(),
        both=float(np.prod(scores[:2], axis=0).mean()),
        coupled=scores[:2, ::2].mean(1).tolist(),
        independent_wicks=scores[:2, 1::2].mean(1).tolist(),
        support={k: v[2] for k, v in log.items()},
    )


@torch.no_grad()
def quote_check(model, exam):
    # Round the synthetic source first, as for quotations on a price lattice.
    x = exam["mixed"][0].reshape(-1, 512, 4)
    changed = 0
    largest = 0.0
    worst = 0.0
    for lo in range(0, len(x), 32):
        vals = x[lo : lo + 32]
        prices = np.round(restore(vals, np.full(len(vals), 1.0e5)), 4)
        inputs = torch.from_numpy(relative(prices))
        z = model(inputs)
        worst = max(
            worst, float((reflection(z) - model(reflection(inputs))).abs().max())
        )
        z2 = np.frombuffer(z.numpy().tobytes(), dtype="<f8").copy().reshape(-1, 2048)
        fields = model.inverse(torch.from_numpy(z2)).numpy()
        if not np.isfinite(fields).all():
            raise ValueError("bad inverse")
        g, b, u, d = fields.transpose(2, 0, 1) / 1.0e4
        c = (g + b).cumsum(1)
        o = c - b
        y = prices[:, :1, :1] * np.exp(
            np.stack([o, np.maximum(o, c) + u, np.minimum(o, c) - d, c], -1)
        )
        changed += int((np.rint(y * 1.0e4) != np.rint(prices * 1.0e4)).sum())
        largest = max(largest, float(abs(y - prices).max()))
    if changed or worst >= 1.0e-9:
        raise ValueError("price/geometry failure")
    return dict(
        windows=len(x),
        ohlc_fields=int(x.size),
        changed=changed,
        max_abs=largest,
        reflection_error=worst,
    )
