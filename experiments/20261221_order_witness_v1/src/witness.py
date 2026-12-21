"""One fixed forensic test on synthetic checkpoints. No real quotes in this process."""

from pathlib import Path
import hashlib
import json
import sys
import torch
import numpy as np
from .lattice import rounded, restore, decode
from .codec import Model
from .check import apply


def draw(n, seed, fit):
    g = np.random.default_rng(seed)
    # 8 segments x 64. Swap the two interior halves of one selected segment.
    q = np.zeros((n, 512, 4), dtype=np.int16)
    span = 64 if fit else 43
    a = g.uniform(-1, 1, size=(n, 2, 512 // span + 1)).repeat(span, 2)[:, :, :512]
    r = 0.28 * a[:, 0] + (1 + 0.45 * a[:, 1]) * g.normal(size=(n, 512))
    q[:, :, 0] = rounded(r)
    q[:, 1:, 1] = rounded(0.14 * g.normal(size=(n, 511)))
    q[:, :, 2:] = rounded(0.43 * np.abs(g.normal(size=(n, 512, 2))))
    which = g.integers(0, 8, n)
    addr = 64 * which[:, None] + np.arange(1, 63)
    s = np.arange(n)[:, None]
    p = q.copy()
    p[s, addr] = np.roll(q[s, addr], 31, axis=1)

    def stats(z):
        x = restore(z[s, addr, 0]).reshape(n, 2, 31)
        return np.stack([x.mean(2), np.sqrt((x * x).mean(2))], 2)

    truth = stats(q)[:, 1] - stats(q)[:, 0]
    assert np.array_equal(truth, stats(p)[:, 0] - stats(p)[:, 1])
    assert np.array_equal(q.sum(1), p.sum(1)) and np.all(truth != 0)
    for elem in [q, p]:
        y = decode(elem, np.zeros(n))
        assert np.all(y[:, :, 1] >= np.maximum(y[:, :, 0], y[:, :, 3])) and np.all(
            y[:, :, 2] <= np.minimum(y[:, :, 0], y[:, :, 3])
        )
    return np.stack([q, p], 1), which, truth


def vectors(net, d):
    q, k, _ = d
    rows = []
    for start in range(0, len(k), 32):
        g = slice(start, start + 32)
        raw = q[g].reshape(-1, 512, 4)
        obs = raw.astype(float) if net is None else apply(net, raw, start == 0)
        blocks = obs.reshape(-1, 2, 8, 64, 4)
        row = blocks[np.arange(len(blocks)), :, k[g]].mean(2) / 160
        rows.append(row)
    return np.concatenate(rows)


def answer(train, target, test, truth):
    # A single linear query per task. No learning of prices, encoders or distances.
    a = train.reshape(-1, 4)
    t = np.stack([target, -target], 1).reshape(-1, 2)
    center = a.mean(0)
    std = a.std(0).clip(1e-7)
    x = (a - center) / std
    w = np.linalg.solve(x.T @ x / len(x) + 0.001 * np.eye(4), x.T @ t / len(x))
    y = (test - center) / std @ w
    one = 0.5 + 0.5 * np.sign(y) * np.sign(np.stack([truth, -truth], 1))
    pair = 0.5 + 0.5 * np.sign(y[:, 0] - y[:, 1]) * np.sign(truth)
    return np.concatenate([pair, one.mean(1)], 1)


def intervals(x):
    gen = np.random.default_rng(9218481)
    sims = []
    for _ in range(100):
        draws = gen.integers(0, len(x), (100, len(x)))
        weights = np.stack([np.bincount(i, minlength=len(x)) for i in draws])
        sims.append(weights @ x / len(x))
    return np.column_stack(
        [x.mean(0), np.quantile(np.vstack(sims), [0.005, 0.995], 0).T]
    ).tolist()


def run(dest):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/origin.json").read_text())
    fit = draw(512, 553212, True)
    test = draw(2048, 762091, False)
    result = {}
    for name in ["initial", *cfg["models"]]:
        net = None
        if name != "initial":
            spec = cfg["models"][name]
            f = root.parents[1] / spec["path"]
            assert hashlib.sha256(f.read_bytes()).hexdigest() == spec["sha256"]
            raw = torch.load(f, map_location="cpu", weights_only=True)
            assert raw["step"] == 768 and raw["seed"] == int(name[:3])
            net = Model()
            net.load_state_dict(raw["net"])
            net.eval().requires_grad_(False)
        result[name] = answer(vectors(net, fit), fit[2], vectors(net, test), test[2])
        if name == "initial":
            assert np.all(result[name] == 0.5)
        print(name, result[name].mean(0), flush=True)
    for s in ["103", "104"]:
        for u, v in [
            ("context", "edge"),
            ("context", "rebuild"),
            ("contrast", "context"),
        ]:
            result[s + "-" + u + "-minus-" + v] = (
                result[s + "-" + u] - result[s + "-" + v]
            )
    report = dict(
        order=["pair_signed", "pair_vol", "individual_signed", "individual_vol"],
        count=len(test[2]),
        results={k: intervals(v) for k, v in result.items()},
    )
    np.savez_compressed(dest / "pairs.npz", position=test[1], truth=test[2], **result)
    (dest / "order.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
