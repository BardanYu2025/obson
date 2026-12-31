"""Finite construction checks. No market data, weights, fit or model inference."""

import json
import sys
from pathlib import Path
from itertools import product
import hashlib

import torch

from refine import merge, split, details, legal, require, aggregate, edges


def exhaustive():
    pool = torch.tensor(list(product(range(-2, 3), repeat=4)), dtype=torch.float64)
    pool = pool[legal(pool)]
    a, b = pool.repeat_interleave(len(pool), 0), pool.repeat(len(pool), 1)
    p = merge(a, b)
    d = details(a, b)
    u, v = split(p, d)
    require(torch.equal(u, a) and torch.equal(v, b), "price loss on exact pairs")
    require(len(torch.unique(torch.cat((p, d), 1), dim=0)) == len(a), "collision")
    raw = torch.tensor(list(product((-8, -2, 0, 2, 8), repeat=4)), dtype=p.dtype)
    s, t = split(
        pool[:, None, :].expand(-1, len(raw), -1),
        raw[None, :, :].expand(len(pool), -1, -1),
    )
    require(legal(s).all() and legal(t).all(), "illegal quote")
    require(torch.equal(merge(s, t), pool[:, None, :].expand_as(s)), "overwrite")
    return dict(
        states=len(pool),
        pairs=len(a),
        gaps=int((a[:, 3] != b[:, 0]).sum()),
        arbitrary=len(pool) * len(raw),
        ties_high=int((d[:, 2] == 0).sum()),
        ties_low=int((d[:, 3] == 0).sum()),
    )


def chain(n, x):
    width = 8
    root = aggregate(x, width)
    levels = []
    scalars = len(root) * 4 - 1
    ranks = [4093 * len(root) // n]
    while width < n:
        children = aggregate(x, width * 2)
        row = list(edges(n, width))
        j, i, k = map(
            torch.tensor, zip(*[(j, i, k) for j, i, k in row if k is not None])
        )
        q = torch.tensor([j for j, i, k in row if k is None], dtype=torch.long)
        r = torch.tensor([i for j, i, k in row if k is None], dtype=torch.long)
        d = details(children[i], children[k])
        levels.append((j, i, k, q, r, d, len(children)))
        scalars += 4 * len(j)
        ranks.append(4093 * len(children) // n)
        width *= 2
    require(scalars == 4 * n - 1 and ranks[-1] == 4093, "wrong budget")
    y = root
    for j, i, k, q, r, d, length in levels:
        u, v = split(y[j], d)
        require(torch.equal(merge(u, v), y[j]), "inconsistent parent")
        z = y.new_empty(length, 4)
        z[i], z[k], z[r] = u, v, y[q]
        require(legal(z).all(), "bad tree")
        y = z
    return float((y - x).abs().max()), ranks


def windows(dtype):
    g = torch.Generator().manual_seed(123754)
    err = []
    for n in range(1, 513):
        w = torch.randn(n, 4, generator=g, dtype=dtype)
        o, c = w[:, 0], w[:, 3]
        x = torch.stack(
            (
                o,
                torch.maximum(o, c) + w[:, 1].abs(),
                torch.minimum(o, c) - w[:, 2].abs(),
                c,
            ),
            1,
        )
        x[::7] = 0
        eps, ranks = chain(n, x)
        err.append(eps)
    require(max(err) <= 128 * torch.finfo(dtype).eps, "numeric drift")
    return dict(
        cases=len(err),
        max_error=max(err),
        worst_n=err.index(max(err)) + 1,
        full_ranks=ranks,
    )


def witness():
    # Coordinate order O,H,L,C, integer ticks. A parent mistake cannot be erased.
    p = torch.tensor([100.0, 104.0, 96.0, 100.0], dtype=torch.float64)
    d = torch.tensor([102.0, 101.0, 3.0, 2.0], dtype=p.dtype)
    x = split(p, d)
    a, b = split(p, torch.tensor([98.0, 99.0, -3.0, -2.0], dtype=p.dtype))
    require(torch.equal(p, merge(*x)) and torch.equal(p, merge(a, b)), "order witness")
    bad = p.clone()
    bad[1] -= 1
    u, v = split(bad, d)
    require(
        torch.equal(merge(u, v), bad)
        and max((u - x[0]).abs().max(), (v - x[1]).abs().max()) == 1,
        "inheritance",
    )
    wrong = torch.tensor([110.0, 101.0, 3.0, 2.0], dtype=p.dtype, requires_grad=True)
    pred = split(p, wrong)
    leaf = sum((s - t).abs().sum() for s, t in zip(pred, x))
    g = float(torch.autograd.grad(leaf, wrong)[0][0])
    aux = float(torch.autograd.grad((wrong - d).abs().sum(), wrong)[0][0])
    require(g == 0 and aux == 1, "clamp counterexample")
    return dict(
        parent=p.tolist(),
        children=torch.stack(x).tolist(),
        other=torch.stack((a, b)).tolist(),
        wrong_high=torch.stack((u, v)).tolist(),
        leaf_gradient=g,
        raw_gradient=aux,
    )


def main(dst):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release = Path(__file__).resolve().parents[1] / "release.json"
    r = dict(
        release=hashlib.sha256(release.read_bytes()).hexdigest(),
        exact=exhaustive(),
        fp32=windows(torch.float32),
        fp64=windows(torch.float64),
        example=witness(),
    )
    with dst.open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
