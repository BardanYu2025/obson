"""Replay already locked synthetic updates. Evaluate with a fresh common readout."""

from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import torch
from .synthetic import sample, run, C


def features(z, ids):
    # No training heads. Interpolate eight relative addresses, four channels each.
    t = ids[:, :, :1] + np.arange(8) * 8
    m = z.reshape(len(z), 64, 4).astype("f8")
    a = np.arange(len(z))[:, None, None]
    u = t // 8
    y = m[a, u] + (m[a, u + 1] - m[a, u]) * (t % 8)[..., None] / 8
    return (y[:, 0] - y[:, 1]).reshape(len(z), 32)


def ridged(x, y):
    n = len(x) // 2
    train = np.flatnonzero(y[:n] != 0)
    test = np.flatnonzero(y[n:] != 0) + n
    scale = np.maximum(x[train].std(0), 1e-6)
    d = x / scale
    fit = d[train]
    w = np.linalg.solve(
        fit.T @ fit + len(train) * 0.01 * np.eye(x.shape[1]), fit.T @ y[train]
    )
    margin = (d[test] @ w) * y[test]
    return dict(n=len(test), score=float(0.5 + 0.5 * np.sign(margin).mean()))


@torch.no_grad()
def check(nets, hard):
    gen = torch.Generator().manual_seed(6161 + hard)
    x, ids = sample(gen, 2048, hard)
    crops = x[torch.arange(len(x))[:, None, None], ids].numpy()
    high = crops[:, :, :, 1].argmax(2)
    low = crops[:, :, :, 2].argmin(2)

    def target(a):
        return np.sign(a[:, 0] - a[:, 1])

    y = dict(high=target(high), low=target(low))
    raw = crops.reshape(len(x), 2, 8, 8, 4).mean(3)
    reps = {"four_average": (raw[:, 0] - raw[:, 1]).reshape(len(x), 32)}
    for name, net in zip(("untrained", "bag", "time"), nets, strict=True):
        data = torch.cat([x, torch.ones_like(x[:, :, :1])], -1)
        z = torch.cat([net.encode(batch) for batch in data.split(128)]).numpy()
        reps[name] = features(z, ids.numpy())
        reps[name + "_wrong"] = features(np.roll(z, len(x) // 4, axis=0), ids.numpy())
    return {
        label: {name: ridged(f, labels) for name, f in reps.items()}
        for label, labels in y.items()
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ref = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/origins.json").read_text()
    )
    replay = {}
    res = {}
    for seed in C["seeds"]:
        replay[seed], nets = run(seed)
        res[seed] = dict(independent=check(nets, False), exchange=check(nets, True))
    assert (
        hashlib.sha256(json.dumps(replay, indent=2).encode()).hexdigest()
        == ref["previous"]["synthetic.json"]
    )
    with Path(sys.argv[1]).open("x") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    print("replay and common decoder-free readback checked")
