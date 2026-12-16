import torch
import json
import numpy as np
import subprocess
import hashlib
from .candles import ROOT, C, random_path
from .net import Memory


def identity(m):
    dig = hashlib.sha256()
    for key, val in sorted(m.state_dict().items()):
        dig.update(key.encode())
        dig.update(val.detach().cpu().numpy().tobytes())
    return dig.hexdigest()


def init(seed, arm):
    torch.manual_seed(seed)
    return Memory(arm)


def tensor_batch(g, n):
    path = random_path(g, n, 513)
    return path[:, :512].contiguous(), path[:, 1:].contiguous()


def entries(c, r, n):
    mask = c > r[:, None]
    start = mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0)))
    ok = start[:, : len(c[0]) - n + 1].copy()
    for j in range(1, n):
        ok &= mask[:, j : j + ok.shape[1]]
    return ok.sum(1).astype(float)


def revision(old, now, k):
    # Compare exactly the same 510 bars, excluding both reference closes.
    c = old[:, 1:-1]
    if not np.array_equal(c, now[:, :-2]):
        raise ValueError("not aligned")
    return entries(c, now[:, -1], k) - entries(c, old[:, -1], k)


def structure(c):
    # First high vs first low, maximum stay above midrange and number of episodes.
    a = c[:, -97:]
    mid = 0.5 * (a.max(1) + a.min(1))
    inside = a > mid[:, None]
    idx = np.arange(1, a.shape[1] + 1)
    longest = (idx - np.maximum.accumulate(idx * ~inside, axis=1)).max(1)
    return np.stack(
        [np.sign(a.argmin(1) - a.argmax(1)), longest, entries(a, mid, 1)], 1
    )


def linear(x, y, other, center=False):
    a = x.mean(0) if center else 0.0
    b = y.mean(0) if center else 0.0
    scale = x.std(0, ddof=1)
    scale[scale < 1e-8] = 1
    u = (x - a) / scale
    w = np.linalg.solve(
        u.T @ u + np.eye(x.shape[1]) * len(x) * C["ridge"], u.T @ (y - b)
    )
    return (other - a) / scale @ w + b


def stats(y, x):
    tie = y == 0
    return dict(
        direction=balanced(y, x),
        mae=float(np.abs(x - y).mean()),
        skill=float(1.0 - np.sum((x - y) ** 2) / np.sum(y**2)),
        same_half=float(np.mean(np.abs(x[tie]) < 0.5)),
        same_one=float(np.mean(np.abs(x[tie]) < 1.0)),
        changed_action=float(np.mean(((x * y > 0) & (np.abs(x) >= 0.5))[~tie])),
    )


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def version():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    commit = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    git("merge-base", "--is-ancestor", commit, "refs/remotes/origin/codex/babel-next")
    seal = ROOT / "release.json"
    if seal.read_bytes() != git("show", commit + ":./release.json"):
        raise ValueError("release")
    for key, value in json.loads(seal.read_text())["files"].items():
        if sha(ROOT / key) != value:
            raise ValueError(key)
    return dict(commit=commit, sha256=sha(seal))


def save(f, x):
    with f.open("x") as stream:
        json.dump(x, stream, allow_nan=False, indent=2, sort_keys=True)


def pair_summary(y):
    return dict(
        up=int((y > 0).sum()), down=int((y < 0).sum()), same=int((y == 0).sum())
    )


def balanced(y, score):
    s = np.sign(score)
    return float(0.5 + 0.25 * (s[y > 0].mean() - s[y < 0].mean()))
