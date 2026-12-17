"""All transfer tests run after removing the assignment, regression and delta heads."""

import numpy as np
import torch
from .model import metric, clock
from .questions import bands, cosine, hit
from .synthetic import TASKS, episode
from .relative import relative, restore


def score(z, y):
    return hit(cosine(z), y)


def fresh(n):
    rng = np.random.default_rng(397768)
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
        hits.append(score(metric(codes).double().numpy(), y))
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


def interval(x):
    rng = np.random.default_rng(128530)
    return [
        float(x.mean()),
        *np.quantile(rng.choice(x, (3000, len(x))).mean(1), [0.025, 0.975]).tolist(),
    ]


def analog_data(n):
    from .stream import pair

    rng = np.random.default_rng(397769)
    # New, independent seven-window families. Six unrelated choices for each query.
    obs = []
    truth = []
    for i in range(n):
        a, b, c = pair(rng, 7, stress=True)
        x = np.stack((a[:, 1:], b[:, 1:]), 0)
        x[:, :, 0, 0] = 0.0
        obs.append(x)
        truth.append(c[:, 1:])
    return np.stack(obs), np.stack(truth)


def response(v):
    x = v.reshape(len(v), 2, 7, -1)
    x = x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))
    return (x[:, :, :1] * x[:, :, 1:]).sum(-1)


def tally(s, t):
    i, j = np.triu_indices(6, 1)
    d = np.sign(s[..., i] - s[..., j])
    u = np.sign(t[:, i] - t[:, j])
    agree = (0.5 + 0.5 * d[:, 0] * d[:, 1]).mean(1)
    oracle = (0.5 + 0.5 * d * u[:, None]).mean((1, 2))
    top = s == s.max(-1, keepdims=True)
    common = (top / top.sum(-1, keepdims=True)).prod(1).sum(-1)
    return np.stack([agree, oracle, common])


@torch.inference_mode()
def analogues(net, examples):
    x, y = examples
    # Independent audit statistic. 32 nonoverlapping sums, not in training.
    truth = y.reshape(len(y), 7, 32, 16).sum(-1)
    truth = truth - truth.mean(-1, keepdims=True)
    truth = truth / np.maximum(1.0e-12, np.linalg.norm(truth, axis=-1, keepdims=True))
    ref = (truth[:, :1] * truth[:, 1:]).sum(-1)
    if isinstance(net, str):
        if net == "signed":
            return tally(response(x[..., :2].sum(-1) @ clock().numpy()), ref)
        v = np.arcsinh(x)
        u = np.concatenate([v, abs(v), v * v, np.tanh(v)], axis=-1)
        return tally(response(clock().numpy().T @ u), ref)
    z = torch.cat(
        [
            reload(net.encode(part))
            for part in torch.from_numpy(x.reshape(-1, 512, 4)).split(32)
        ]
    )
    v = metric(z).double().numpy()
    score = tally(response(v.reshape(len(x), 2, 7, -1)), ref)
    return score
