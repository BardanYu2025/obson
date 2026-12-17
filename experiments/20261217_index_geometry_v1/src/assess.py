"""All transfer tests run after removing the assignment, regression and delta heads."""

import numpy as np
import torch
from .model import split, clock
from .stream import data
from .questions import bands, cosine, hit
from .synthetic import TASKS, episode
from .relative import relative, restore


def score(z, y):
    return hit(cosine(z), y)


def fresh(n):
    rng = np.random.default_rng(716984)
    bank = {}
    for task in TASKS:
        x, y = zip(*(episode(rng, task) for _ in range(n)))
        bank[task] = (np.stack(x), np.array(y))
    return bank


def analytic(bank):
    full = []
    fixed = []
    same = []
    for task, (x, y) in bank.items():
        v = x.reshape(-1, 512, 4)
        a = v.copy()
        a = np.arcsinh(a)
        full.append(score((clock().double().numpy().T @ a).reshape(len(a), -1), y))
        lifted = np.concatenate([a, np.abs(a), a * a, np.tanh(a)], axis=-1)
        z = (clock().double().numpy().T @ lifted).reshape(len(a), -1).astype(np.float32)
        same.append(score(z.astype(np.float64), y))
        # Strong hand-built competitor given the type of question.
        h = bands(v)[2 if task == "repetition" else 0]
        fixed.append(score(h, y))
    return dict(raw=np.stack(full), fixed=np.stack(fixed), same=np.stack(same))


def reload(t):
    u = t.detach().contiguous().numpy()
    return torch.from_numpy(
        np.frombuffer(u.tobytes(), dtype=u.dtype).reshape(u.shape).copy()
    )


@torch.inference_mode()
def direct(net, bank):
    hits = []
    for task, (x, y) in bank.items():
        v = torch.from_numpy(x.reshape(-1, 512, 4))
        codes = torch.cat([reload(net.encode(g)) for g in v.split(24)])
        hits.append(score(codes.flatten(1).double().numpy(), y))
    return np.stack(hits)


@torch.inference_mode()
def readback(net, raw):
    quote = np.round(restore(raw.numpy(), np.full(len(raw), 1.0e5)), 4)
    f = relative(quote)
    v = torch.from_numpy(f)
    z, r = net.pack(v)
    q = reload(z)
    res = reload(r)
    recovered = net.restore(q, res).numpy()
    err = float(np.max(np.abs(f - recovered)))
    g, b, u, d = recovered.transpose(2, 0, 1) / 10000.0
    c = (g + b).cumsum(1)
    o = c - b
    result = quote[:, 0, 0, None, None] * np.exp(
        np.stack([o, np.maximum(o, c) + u, np.minimum(o, c) - d, c], -1)
    )
    if (
        not np.isfinite(err)
        or err >= 1e-8
        or not np.array_equal(np.rint(result * 10000), np.rint(quote * 10000))
    ):
        raise ValueError("not reversible")
    return dict(
        fields=int(f.size),
        changed=0,
        max_error=err,
        code_bytes=q[0].nbytes,
        residual_bytes=res[0].nbytes,
        only_code_field_mae=float(res.abs().mean()),
    )


@torch.inference_mode()
def held_accuracy(model, x):
    # Never optimized at length 128. Compare opposite halves only.
    n = 128
    out = []
    for block in x.split(24):
        v, mask, h = split(block, n)
        z = reload(model.state.encode(v, mask))
        diff = model.predict(z, n, h)
        # triu indices (0,2) and (1,3)
        out.append((0.5 + 0.5 * diff[:, [1, 4]].sign()).mean(1))
    return torch.cat(out).numpy()


@torch.inference_mode()
def rolling(net, seed):
    a, b, _ = data(np.random.default_rng(seed), 96)
    z = net.encode(a).flatten(1)
    w = net.encode(b).flatten(1)
    return (
        torch.nn.functional.cosine_similarity(z, w)
        - torch.nn.functional.cosine_similarity(z, w.roll(1, 0))
    ).numpy()


def interval(x):
    rng = np.random.default_rng(128530)
    return [
        float(x.mean()),
        *np.quantile(rng.choice(x, (3000, len(x))).mean(1), [0.025, 0.975]).tolist(),
    ]
