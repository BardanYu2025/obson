"""Frozen artificial checkpoints. Per-record linear read and joint four-way test."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from .attention import Memory, timeline

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT / "configs/plan.json").read_text())


def build(n, seed, widths, wick=False):
    # Two histories contain the same unsigned movements. Relative maxima are a and b.
    # The two endings are both placed on both histories, including the two crossed ones.
    rng = np.random.default_rng(seed)
    v = np.zeros((n, 2, 2, 512, 4), dtype="i8")
    for i in range(n):
        a = int(rng.integers(55, 241))
        b = a + int(rng.integers(70, 356))
        gap = b - a
        w = int(rng.choice(widths))
        tail = int(rng.choice([8, 16, 24, 32]))
        end = 511 - tail
        start = end - 2 * w
        level = np.zeros((2, 512), dtype="i8")
        level[:, 1 : start - 1] = rng.integers(-a // 2, a // 2 + 1, size=start - 2)
        x = np.sort(rng.integers(0, b + 1, size=w - 1))
        wave = np.r_[x, b, x[::-1], 0]
        level[0, start:end] = -wave
        level[1, start:end] = -wave if wick else wave
        level[:, end:511:2] = a
        r = np.diff(level, prepend=0)
        v[i, :, :, :, 0] = r[:, None]
        v[i, :, :, :, 2] = (-r[:, None]).clip(0)
        v[i, :, :, :, 3] = r[:, None].clip(0)
        if wick:
            row = int(rng.integers(1, 240))
            v[i, 1, :, row, 2] = b - level[1, row]
        for j in range(2):
            close = int(rng.integers(1, a)) if not j else a + int(rng.integers(1, gap))
            high = (
                a + int(rng.integers(1, gap))
                if not j
                else b + int(rng.integers(1, gap))
            )
            v[i, :, j, -1] = [close, 0, high - close, close + int(rng.integers(1, a))]
    assert (abs(v[:, 0, :, :, 0]) == abs(v[:, 1, :, :, 0])).all()
    assert (v[:, 0, :, -9:] == v[:, 1, :, -9:]).all()
    assert (v[:, :, 0, :511] == v[:, :, 1, :511]).all()
    p = timeline(torch.tensor(v).flatten(0, 2)).reshape(n, 2, 2, 512, 4).numpy()
    high = p[:, :, :, :511, 1].max(3)
    hit = (p[:, :, :, -1, 1] > high) & (p[:, :, :, -1, 3] <= high)
    assert (hit == np.eye(2, dtype=bool)).all()
    return torch.tensor(v).float()


def features(net, x, spatial):
    if net is None:
        return (
            timeline(x)[:, :, [1, 3]]
            .float()
            .reshape(len(x), 16, 32, 2)
            .mean(2)
            .flatten(1)
        )
    return net.read(net(x, spatial))


@torch.no_grad()
def scored(net, x, spatial):
    # One observation at a time. No labels or paired features are concatenated.
    v = (
        torch.cat([features(net, t, spatial) for t in x.flatten(0, 2).split(64)])
        .double()
        .numpy()
    )
    y = np.tile([1.0, -1.0, -1.0, 1.0], len(x))
    n = C["cal"] * 4
    mu = v[:n].mean(0)
    h = (v - mu) / v[:n].std(0).clip(0.0001)
    w = np.linalg.solve(
        h[:n].T @ h[:n] + n * C["ridge"] * np.eye(h.shape[1]), h[:n].T @ y[:n]
    )
    signed = (h[n:] @ w * y[n:]).reshape(-1, 4)
    credit = (signed > 0) + 0.5 * (signed == 0)
    cross = signed.sum(1)
    # Tiny residuals from float summation must count as ties.
    rank = 0.5 + 0.5 * np.sign(np.where(abs(cross) < 1e-9, 0.0, cross))
    return np.stack([credit.mean(1), (signed > 0).all(1), rank, cross], 1)


def bound(v):
    a = v.mean(0)
    d = 2.576 * v.std(0, ddof=1) / np.sqrt(len(v))
    return np.stack([a, a - d, a + d], 1).tolist()


def experiment(dst):
    dst.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for path, sha in C["checkpoints"].items():
        assert hashlib.sha256((ROOT.parents[1] / path).read_bytes()).hexdigest() == sha
    sets = {}
    for name, wick in (("wave", False), ("wick", True)):
        sets[name] = torch.cat(
            [
                build(C["cal"], C["cal_seed"], C["cal_width"], wick),
                build(C["test"], C["test_seed"], C["test_width"], wick),
            ]
        )
    result = {}
    for key, x in sets.items():
        raw = {"fixed": scored(None, x, False)}
        assert np.all(raw["fixed"][:, 2] == 0.5)
        for seed in C["seeds"]:
            torch.manual_seed(seed)
            net = Memory()
            sha = hashlib.sha256(
                b"".join(p.detach().numpy().tobytes() for p in net.parameters())
            ).hexdigest()
            assert sha == C["init"][str(seed)]
            raw[str(seed) + "-init"] = scored(net, x, True)
            for arm in C["arms"]:
                p = ROOT.parents[1] / C["frozen"] / str(seed) / (arm + ".pt")
                m, _ = torch.load(p, weights_only=True, map_location="cpu")
                net.load_state_dict(m, strict=True)
                raw[str(seed) + "-" + arm] = scored(net, x, arm.startswith("G"))
        np.savez_compressed(dst / (key + ".npz"), **raw)
        a = {k: bound(v) for k, v in raw.items()}
        for seed in C["seeds"]:
            for ref in ("init", "T0", "T1", "G0"):
                a[f"{seed}-diff-{ref}"] = bound(
                    raw[f"{seed}-G1"] - raw[f"{seed}-{ref}"]
                )
        result[key] = a
    (dst / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    experiment(Path(sys.argv[1]))
