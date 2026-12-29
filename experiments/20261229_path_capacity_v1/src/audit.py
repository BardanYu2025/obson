"""Projection certificate only. No learned parameters, development data or weights."""

import json, sys
from pathlib import Path
import numpy as np
from checks import sha, seal, ROOT, ensure


def windows(folder):
    for f, spec in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        ensure(sha(folder / f) == spec["sha256"], f)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    rows = json.loads((folder / "runs.json").read_text())
    cut = np.datetime64("2021-01-01", "m").astype(int)
    hold = {"AP", "IM", "SR", "au", "eg", "jd", "nr", "sc"}
    addrs = [
        (p, j)
        for p, c, k, s, i, m in rows
        if k == 1 and s == "train" and p not in hold
        for j in range(i, i + m - 511, 512)
        if tape[j + 511, 0] < cut
    ]
    ix = np.array([j for _, j in addrs])
    ensure(len(ix) == 24012 and (np.diff(ix) >= 512).all(), "addresses")
    product = np.array([p for p, j in addrs])
    start, end = tape[ix, 0], tape[ix + 511, 0]
    ids = np.random.default_rng(17117).permutation(len(ix)).reshape(-1, 3)
    ids = np.take_along_axis(ids, np.argsort(-end[ids], axis=1), axis=1)
    p = np.sort(product[ids], axis=1)
    take = (
        (start[ids[:, 0]] > end[ids[:, 1]])
        & (start[ids[:, 1]] > end[ids[:, 2]])
        & (p[:, 0] != p[:, 1])
        & (p[:, 1] != p[:, 2])
    )
    ids = ids[take]
    ensure(len(np.unique(ids)) == 3 * len(ids), "reused window")
    t = tape[ix[ids].reshape(-1, 1) + np.arange(512), 1:]
    ensure(t.min() > 0, "invalid quote")
    return t, len(np.unique(product[ids[:, 0]]))


def coord(x, odd):
    t = x.mean(-1)
    t -= t.mean(-1, keepdims=True)
    h = t + (-1 if odd else 1) * t[..., ::-1]
    return h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-7)


def project(v, m):
    width = v.shape[-1] // m
    return v.reshape(*v.shape[:-1], m, width).sum(-1) / np.sqrt(width)


def margin(v):
    return ((v[:, 0] * v[:, 1]).sum(-1)).prod(-1) - ((v[:, 0] * v[:, 2]).sum(-1)).prod(
        -1
    )


def truth(x, odd):
    if not odd:
        s = 2 * x.mean((-1, -2)) - x[..., 0, 0] - x[..., -1, 3]
        return np.sign(np.where(abs(s) < 1.0e-10, 0, s)).prod(-1)

    def at(y):
        z = y == y.max(-1, keepdims=True)
        return (z * np.arange(y.shape[-1])).sum(-1) / z.sum(-1)

    return np.sign(at(-x[..., 2]) - at(x[..., 1])).prod(-1)


def audit(t, n, m, odd):
    raw = t[:, -n:].reshape(-1, 3, 2, n // 2, 4)
    x = 1.0e4 * np.log(raw / raw[:, :, :, :1, :1])
    y = truth(raw if odd else x, odd)
    use = (y[:, 0] != 0) & (y[:, 1] * y[:, 2] < 0)
    sign = y[:, 0] * y[:, 1]
    v = coord(x, odd)
    a, b = margin(v), margin(project(v, m))
    move = np.sign(raw[..., -1, 3] - raw[..., 0, 0]).prod(-1)
    net = move[:, 0] * (move[:, 1] - move[:, 2])
    hard = use & (net == 0)

    def correct(s, eligible):
        ensure(eligible.any(), "no labels")
        return float(((1 + np.sign(s[eligible] * sign[eligible])) / 2).mean())

    def hit(a, b):
        return float(((1 + np.sign(a * b)) / 2).mean())

    return dict(
        bins_per_half=m,
        dim=(m // 2 - (not odd)) ** 2,
        margin_correlation=float(np.corrcoef(a, b)[0, 1]),
        same_preference=hit(a, b),
        n=int(use.sum()),
        net_tied=int(hard.sum()),
        full=correct(a, use),
        pooled=correct(b, use),
        direction_only=correct(net, use),
        full_if_net_tied=correct(a, hard),
        pooled_if_net_tied=correct(b, hard),
    )


if __name__ == "__main__":
    release = seal()
    t, products = windows(Path(sys.argv[1]))
    out = {
        str(n): {k: audit(t, n, m, i) for i, k in enumerate(["shape", "order"])}
        for n, m in [(64, 32), (128, 32), (512, 64)]
    }
    print(
        json.dumps(
            dict(identity=release, products=products, triples=len(t) // 3, rows=out),
            indent=2,
            allow_nan=False,
        )
    )
