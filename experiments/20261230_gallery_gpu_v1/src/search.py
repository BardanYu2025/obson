"""FP32 records, exact exhaustive FP64 cosine. Original order resolves ties."""

import numpy as np
import torch
from .identity import CFG
from .inference import batch, encode_batch, decode, validate
from .address import quotes
from .storage import materialize, arrays


def price_vector(x):
    rel = np.log(x / 1e4) * 1e4
    rel -= rel[:, :1, :1].copy()
    width = rel[:, :, 1] - rel[:, :, 2]
    width[:, 1:] += abs(rel[:, 1:, 0] - rel[:, :-1, 3])
    scale = width.mean(1)
    y = (rel / np.where(scale > 0, scale, 1)[:, None, None].astype("f4")).astype("f4")
    return y.reshape(len(x), -1)


def content(z):
    validate(z)
    assert (z[:, 0] == 512).all()
    return z[:, 3:].copy()


def price_checks(net, z, q):
    y = decode(net, z)
    delta = 1e4 * np.abs(np.log(y / q))
    return np.column_stack(
        [
            delta.mean((1, 2)),
            delta[:, :64].mean((1, 2)),
            delta[:, -64:].mean((1, 2)),
            (delta.max(2) < 0.5).mean(1),
            (delta[:, :256].max(2) < 0.5).mean(1),
        ]
    )


def make_chunk(net, tape, offsets, audit):
    v, stats = [], []
    for s in batch(len(offsets)):
        x = quotes(tape, offsets[s])
        assert x.shape[1:] == (512, 4) and (x > 0).all()
        if net is None:
            v.append(price_vector(x))
        else:
            q = x / 1e4
            z = encode_batch(net, q)
            v.append(content(z))
            if audit:
                stats.append(price_checks(net, z, q))
    return dict(
        v=np.concatenate(v),
        offsets=offsets,
        price=np.concatenate(stats) if stats else np.empty((0, 5)),
    )


def embeddings(folder, plan, model, tape, idx, trained, *, replay_only=False):
    n = len(idx.offsets)
    if not replay_only and (folder.name == "price") != (model is None):
        raise ValueError("wrong source")
    width = 2048 if folder.name == "price" else 4093
    v = np.empty((n, width), dtype="f4")
    checks = []
    for start, end in ((0, idx.m), (idx.m, n)):
        for a in range(start, end, CFG["chunk"]):
            b = min(a + CFG["chunk"], end)
            audit = trained and start == idx.m
            f = folder / f"part-{a:06}.npz"

            def build():
                if replay_only:
                    raise ValueError("cache receipt absent after ranking")
                return make_chunk(model, tape, idx.offsets[a:b], audit)

            materialize(f, plan, build)
            z = arrays(f)
            assert np.array_equal(z["offsets"], idx.offsets[a:b])
            assert z["v"].shape == v[a:b].shape and z["v"].dtype == v.dtype
            assert z["price"].shape == ((b - a if audit else 0), 5)
            v[a:b] = z["v"]
            checks.append(z["price"])
            if not replay_only:
                print(folder.name, "encoded", b, "/", n, flush=True)
    return v, np.concatenate(checks)


def unit(v):
    if not np.isfinite(v).all():
        raise ValueError("nonfinite vector")
    u = v.astype("f8")
    den = np.linalg.norm(u, axis=1, keepdims=True)
    if not (den > 1e-12).all():
        raise ValueError("zero vector")
    u /= den
    return u


def best(sim, k):
    rows = np.arange(len(sim))
    ids, score = [], []
    for _ in range(k):
        j = sim.argmax(1)
        ids.append(j)
        score.append(sim[rows, j])
        sim[rows, j] = -np.inf
    scores = np.stack(score, 1)
    if not np.isfinite(scores).all():
        raise ValueError("short gallery")
    return np.stack(ids, 1), scores


def rank(v, products, eight, dev):
    # The only information beyond the vectors is the candidate universe and the product veto.
    n = len(eight)
    m = len(v) - n
    assert (
        len(products) == len(v)
        and eight.shape == (n, 8)
        and 0 <= eight.min()
        and eight.max() < m
    )
    assert (products[eight] != products[m:, None]).all()
    _, p = np.unique(products, return_inverse=True)
    u = torch.from_numpy(unit(v)).to(dev)
    found = []
    for s in batch(n, CFG["tile"]):
        sim = (u[m:][s] @ u[:m].T).cpu().numpy()
        if not (np.abs(sim) <= 1.0000000001).all():
            raise ValueError("cosine")
        sim[p[m:][s, None] == p[None, :m]] = -np.inf
        small = np.take_along_axis(sim, eight[s], axis=1)
        ids, score = best(sim, 5)
        assert (score[:, 0] >= small.max(1)).all()
        found.append((ids, score, small))
    top, cos, old = [np.concatenate(a) for a in zip(*found, strict=True)]
    assert (products[top] != products[m:, None]).all()
    return dict(top=top, cos=cos, eight=old)


def compute(folder, plan, net, tape, idx, trained, dev):
    def make():
        vectors, price = embeddings(folder, plan, net, tape, idx, trained)
        return dict(**rank(vectors, idx.products, idx.eight, dev), price=price)

    path = folder / "rank.npz"
    return materialize(path, plan, make)
