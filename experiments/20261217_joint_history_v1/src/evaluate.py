"""Only serialized final states reach content probes and cosine retrieval. No training labels from these queries."""

import torch
import numpy as np
from .stream import pair
from .synthetic import episode, TASKS
from .questions import hit, cosine
from .targets import truth, profile

ENDS = np.array([48, 113, 175, 237, 308, 362, 438, 499])


def test_data(seed, b, stress=True):
    x, y, _ = pair(np.random.default_rng(seed), b, stress)
    return torch.from_numpy(np.stack([x[:, 1:], y[:, 1:]])).float().clone()


def moves(v):
    line = np.cumsum(v, axis=1)
    return line[:, ENDS] - line[:, ENDS - 31]


def bits(x, y):
    return 0.5 + 0.5 * np.sign(x) * np.sign(y)


def frozen(z):
    v = z.detach().contiguous().numpy()
    return np.frombuffer(v.tobytes(), dtype=v.dtype).copy().reshape(v.shape)


@torch.inference_mode()
def states(net, tensors, arm, diag=False):
    all = []
    for batch in tensors.split(24):
        z = net(batch, arm, diagnose=diag)
        if not diag:
            z = (z,)
        all.append([frozen(v) for v in z])
    return [np.concatenate(axis) for axis in zip(*all, strict=True)]


def ridge(x, y, q):
    x = x.astype("float64")
    u = x.mean(0)
    s = x.std(0).clip(1.0e-6)
    x = (x - u) / s
    w = np.linalg.solve(
        x.T @ x + 0.03 * len(x) * np.eye(x.shape[1]), x.T @ (y - y.mean(0))
    )
    return (q - u) / s @ w + y.mean(0)


def independent(y):
    r = y[:, :, 0]
    s = np.cumsum(r, axis=1)
    o = s - r + y[:, :, 1]
    top = np.maximum(s, o) + y[:, :, 2]
    low = np.minimum(s, o) - y[:, :, 3]
    # Which of two disjoint 47-bar stretches has the larger total range?
    a = slice(33, 80)
    b = slice(162, 209)

    def width(span):
        return top[:, span].max(1) - low[:, span].min(1)

    return np.stack(
        [
            np.sign(width(a) - width(b)),
            np.sign(s[:, 50:178].argmax(1) - s[:, 50:178].argmin(1)),
        ],
        1,
    )


def probes(y):
    return np.concatenate([np.sign(moves(y[:, :, 0])), independent(y)], 1)


def wick(rng):
    # Each candidate is literally the same set of four-field bars in a new order.
    # All closes, opens and the first and last 16 bars are identical within the bank.
    def draw():
        quiet = rng.lognormal(-1.0, 0.65, (6, 40, 2))
        loud = rng.lognormal(0.20, 0.65, (6, 40, 2))
        tail = rng.lognormal(-0.4, 0.6, (32, 2))
        vals = []
        for k in range(1, 7):
            pieces = [tail[:16]]
            for i in np.array_split(np.arange(6), k):
                pieces.extend((loud[i].reshape(-1, 2), quiet[i].reshape(-1, 2)))
            vals.append(np.concatenate([*pieces, tail[16:]]))
        y = np.array(vals) * rng.uniform(0.5, 1.5)
        return np.concatenate((np.zeros_like(y), y), -1)

    i = rng.integers(6)
    return np.concatenate((draw()[i : i + 1], draw())), int(i)


def examples(n):
    rng = np.random.default_rng(519770)
    out = {}
    for t in TASKS:
        x, y = zip(*(episode(rng, t) for _ in range(n)))
        out[t] = (
            torch.from_numpy(np.stack(x).reshape(-1, 512, 4)).float(),
            np.array(y),
        )
    xx, yy = zip(*(wick(rng) for _ in range(n)))
    out["wick"] = (
        torch.from_numpy(np.stack(xx).reshape(-1, 512, 4)).float(),
        np.array(yy),
    )
    return out


def dataset():
    support = test_data(340420, 768)[0]
    a, b = test_data(340421, 512)
    for x in (support, a, b):
        x[:, 0, 0] = 0
    return support, a, b, examples(256)


def fixed(x):
    # Matched scalar budget. 24 low modes of price movements, 24 more of local range.
    basis = np.cos((np.arange(512) + 0.5)[:, None] * np.arange(1, 25) * np.pi / 512)
    return np.concatenate(
        [
            (x[:, :, 0] + x[:, :, 1]) @ basis,
            (np.abs(x[:, :, 1]) + x[:, :, 2] + x[:, :, 3]) @ basis,
        ],
        1,
    )


@torch.inference_mode()
def evaluate(net, arm, items, audit=False):
    s, a, b, bank = items
    y, yb = truth(a).numpy(), truth(b).numpy()
    sy = probes(truth(s).numpy())
    target = probes(y)
    cal = states(net.encoder, s, arm, arm == "active" and audit)
    z0 = cal[0]
    versions = states(net.encoder, a, arm, arm == "active" and audit)
    z = versions[0]
    pred = net.decode(torch.from_numpy(z)).numpy()
    prices = y[:, :, 0]
    goal = moves(prices)
    guess = moves(pred[:, :, 0])
    other = moves(yb[:, :, 0])
    conflict = goal * other < 0
    data = {
        "read": bits(goal, guess),
        "probe": bits(target, ridge(z0, sy, z)),
        "private": np.where(conflict, bits(goal, guess), 0.0),
        "conflict": conflict,
        "direction": bits(prices, pred[:, :, 0]).mean(1),
        "mae": np.abs(prices - pred[:, :, 0]).mean(1),
        "spread": z.std(0),
        "prices": np.abs(pred - y).mean(1),
        "cos_mean": (
            np.square(
                (z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-12)).sum(axis=0)
            ).sum()
            - len(z)
        )
        / (len(z) * (len(z) - 1)),
        "wrong": bits(goal, np.roll(guess, 1, axis=0)),
    }
    if audit:
        if arm == "active":
            data["root_probe"] = bits(target, ridge(cal[1], sy, versions[1]))
        for key, state in zip(["root", "mismatch_q", "mismatch_raw"], versions[1:]):
            alt = net.decode(torch.from_numpy(state)).numpy()
            data[key] = bits(goal, moves(alt[:, :, 0]))
        scores = []
        for v, label in bank.values():
            codes = states(net.encoder, v, arm)[0]
            scores.append(hit(cosine(codes.astype("float64")), label))
            if len(scores) >= 3:
                name = "wick" if len(scores) == 4 else "repeat"
                # Diagnostic only. Retrain a fresh affine read on the same independent support states.
                estimate = ridge(z0, profile(s).numpy(), codes)
                trained = net.amplitude(torch.from_numpy(codes)).numpy()
                for method, values in [("new", estimate), ("head", trained)]:
                    data[method + name] = hit(
                        cosine(values - values.mean(1, keepdims=True)), label
                    )
        data["retrieval"] = np.stack(scores)
        # Alter only the most distant bar and measure the effect on z.
        edit = a.clone()
        edit[:, 0, 1] += 1.0
        data["oldest"] = np.linalg.norm(states(net.encoder, edit, arm)[0] - z, axis=-1)
    return data


def refs(items):
    s, a, b, bank = items
    sy = probes(truth(s).numpy())
    target = probes(truth(a).numpy())
    r = bits(target, ridge(fixed(s.numpy()), sy, fixed(a.numpy())))
    scores = [hit(cosine(fixed(v.numpy())), y) for v, y in bank.values()]
    return dict(probe=r, retrieval=np.stack(scores))


def summary(a):
    return dict(
        far=float(a["read"][:, :4].mean()),
        near=float(a["read"][:, 4:].mean()),
        own_opposed=float(a["private"].sum() / a["conflict"].sum()),
        opposed_count=int(a["conflict"].sum()),
        probe_far=float(a["probe"][:, :4].mean()),
        probe_extra=a["probe"][:, 8:].mean(0).tolist(),
        wrong=float(a["wrong"][:, :4].mean()),
        direction=float(a["direction"].mean()),
        mae=float(a["mae"].mean()),
        **{
            k: float(a[k][:, :4].mean())
            for k in ["root", "mismatch_q", "mismatch_raw"]
            if k in a
        },
        **(
            {
                "retrieval": a["retrieval"].mean(1).tolist(),
                "oldest_median_norm": float(np.median(a["oldest"])),
            }
            if "retrieval" in a
            else {}
        ),
    )


def ci(values):
    q = np.random.default_rng(848120).choice(values, (3000, len(values))).mean(1)
    return [
        float(values.mean()),
        float(np.quantile(q, 0.025)),
        float(np.quantile(q, 0.975)),
    ]
