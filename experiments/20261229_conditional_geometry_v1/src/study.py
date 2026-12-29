"""Exact subclass of the two orthogonal layers, adapted on generated inputs only."""

import hashlib
import math
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from cases import BATCH, D, K, TRAIN, query, targets, packet
from writer import Axis, transform, reverse, chart, inv, standardize


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def init(seed):
    a = Axis(K, seed)
    a.initialize()
    return a


def basis(x, seed):
    # R=I-2PP^T takes E=[e_1...e_K] into an orthonormal basis for
    # a random sketch of the TRAINING covariance range. No teacher or task used.
    mean, rms = standardize(x)
    rng = torch.Generator().manual_seed(seed + 10309)
    y = (x.double() - mean) / rms
    U = torch.linalg.qr(y.T @ torch.randn(len(y), K, generator=rng, dtype=y.dtype)).Q
    a, _, b = torch.linalg.svd(U[:K])
    W = U @ (a @ b).T
    v = W.clone()
    v[:K] -= torch.eye(K)
    p = torch.linalg.qr(v).Q
    torch.testing.assert_close(W, reflect(torch.eye(K, D, dtype=y.dtype), p).T)
    return mean, rms, p


def reflect(t, p):
    return t - 2 * ((t @ p) @ p.T)


def coords(x, params):
    mu, rms, p = params
    return reflect((x.double() - mu) / rms, p)


def saved(x, params, mats):
    t = coords(x, params)
    z = transform(t[..., :K], mats)
    return torch.cat((z, chart(chart(t[..., K:]))), -1).float()


def restore(z, params, mats):
    mu, rms, p = params
    t = torch.cat(
        [reverse(z[..., :K].double(), mats), inv(inv(z[..., K:].double()))], -1
    )
    return (reflect(t, p) * rms + mu).float()


def mix(x):
    a, b, c, d = x.unbind(-2)
    return ((a - b) - (c - d)) / 4


def norm(t):
    return normalize(t - t.mean(-1, keepdim=True), dim=-1, eps=1e-7)


def order(seed, size, epochs):
    assert size % (6 * BATCH) == 0
    rng = np.random.default_rng(seed + 11977)
    grid = rng.permutation(size).reshape(-1, 6)
    rows = []
    for e in range(epochs):
        if e % 6 == 0:
            perm = rng.random(grid.shape).argsort(1)
        pos = (np.arange(6)[None, :] + perm[:, e % 6, None]) % 6
        cols = np.take_along_axis(grid, pos, axis=1).T
        rows.append(
            np.stack([rng.permutation(col) for col in cols])
            .reshape(3, 2, -1, BATCH)
            .transpose(2, 0, 1, 3)
        )
    ans = np.array(rows)
    assert (np.sort(ans.reshape(epochs, -1), axis=1) == np.arange(size)).all()
    assert all(
        np.all(np.bincount(ans[:, :, j, k].reshape(-1)) == epochs // 6)
        for j in range(3)
        for k in range(2)
    )
    return torch.tensor(ans)


def split(x, params):
    t = coords(x, params)
    return t[..., :K].contiguous(), chart(chart(t[..., K:])).float()


def make_cache(net, q, b, params, crop, raw):
    right = split(packet(q, None if raw else b[:, :, 0], raw)[:, 3:], params)
    left = []
    for n in TRAIN:
        head, tail, ordinary = [], [], []
        for i in range(0, len(q), 128):
            s = slice(i, i + 128)
            pieces = []
            for t in [False, True]:
                v = query(net, q[s], None if raw else b[s], n, crop, raw, t)
                pieces.append(v if not t else v[:, 1:])
            active, inactive = split(torch.cat(pieces, 1), params)
            head.append(active)
            tail.append(mix(both(inactive.double())).float())
            ordinary.append(inactive[:, 0].contiguous())
        left.append(
            (torch.cat(head), torch.cat(tail), torch.cat(ordinary), targets(q, n))
        )
    return left, right


def both(t):
    return torch.stack([t[..., [0, 1, 2, 3], :], t[..., [0, 4, 5, 6], :]], -3)


def batch(cache, ids):
    left, (r, tail) = cache
    x, t, base, direct = [], [], [], []
    extra = []
    for (head, shift, plain, tagged), (i, j) in zip(left, ids, strict=True):
        teach, sign = tagged
        a, b = tail[i].double(), tail[j].double()
        extra.append((sign[i], sign[j], r[i], a @ b.T, (a * a).sum(1), (b * b).sum(1)))
        x.append(torch.cat([head[i], r[j, None]], 1))
        t.append(
            torch.stack(
                [
                    (
                        v[i].transpose(0, 1) @ v[j].transpose(0, 1).transpose(-1, -2)
                    ).prod(0)
                    for v in teach
                ]
            )
        )
        ref = tail[j].double().T
        base.append(shift[i].double().transpose(0, 1) @ ref)
        direct.append(plain[i].double() @ ref)
    return tuple(
        torch.stack(v) for v in (x, t, base, direct, *zip(*extra, strict=True))
    )


def projection(g):
    u = (g[..., None] == g[..., None, :]).double()
    return torch.eye(g.shape[-1], dtype=u.dtype) - u / u.sum(-1, keepdim=True)


def conditional_score(s, r):
    a = s - s.mean(-1, keepdim=True)
    # Keep any undesirable trend in the denominator. No per-example normalisation.
    return (
        normalize(a.flatten(-2), dim=-1, eps=1.0e-7)
        * normalize(r.flatten(-2), dim=-1, eps=1.0e-7)
    ).sum(-1)


def full_cosine(x, y, tail, dx, dy):
    a = (x.square().sum(-1) + dx).sqrt().clamp_min(1.0e-12)
    b = (y.square().sum(-1) + dy).sqrt().clamp_min(1.0e-12)
    return (x @ y.transpose(-2, -1) + tail) / (a[..., None] * b[..., None, :])


def forward(mats, item, mode):
    x, t, base, plain, gi, gj, unmodified, tail, dx, dy = item
    z = transform(x, mats).float().double()
    key = z[:, :, 7]
    g = mix(both(z)).transpose(1, 2) @ key.transpose(-2, -1)[:, None] + base
    score = g
    if mode == "plain":
        v = z[:, :, 0] @ key.transpose(-2, -1) + plain
        score = torch.stack([v, v], 1)
    if mode in ("cosine", "raw_cosine"):
        v = transform(unmodified, mats).float().double()
        a = full_cosine(v, key, tail, dx, dy)
        score = torch.stack([a, a], 1)
    goal = t[:, [0, 2]]
    bow = (norm(score[:, 0]) * norm(goal[:, 0])).sum(-1).mean(-1)
    before = goal[:, 1]
    residual = projection(gi) @ before @ projection(gj)
    assert (residual.square().sum((-2, -1)) > 1.0e-14).all()
    if mode == "mismatch":
        residual = residual.roll(1, -1)
    if mode == "D":
        # Keep baseline reduction and derivatives exactly as in the previous release.
        rho = (norm(score) * norm(goal)).sum(-1).mean(-1)
    else:
        rho = torch.stack([bow, conditional_score(score[:, 1], residual)], 1)
    energy = residual.square().sum((-2, -1)) / (
        before - before.mean(-1, keepdim=True)
    ).square().sum((-2, -1)).clamp_min(1.0e-14)
    return rho, energy


def state(layer, opt, seed, mode, history, root):
    weights = layer.state_dict()
    path = root / (mode + ".pt")
    with path.open("xb") as out:
        torch.save(
            dict(
                seed=seed,
                mode=mode,
                weights=weights,
                adam=opt.state_dict(),
                history=history,
            ),
            out,
        )
    new = init(seed)
    v = torch.load(path, map_location="cpu", weights_only=True)
    new.load_state_dict(v["weights"])
    assert torch.equal(new.weights, layer.weights) and torch.equal(new.bias, layer.bias)
    return new.eval().requires_grad_(False).matrices()


def fit(cache, ids, modes, seed, root):
    layers = {mode: init(seed) for mode in modes}
    opt = {
        key: torch.optim.Adam(m.parameters(), lr=0.002, foreach=False)
        for key, m in layers.items()
    }
    history = {key: [] for key in modes}
    init_hash = digest(layers[modes[0]].weights.detach())
    assert all(digest(m.weights.detach()) == init_hash for m in layers.values())
    start = time.monotonic()
    for e, epoch in enumerate(ids):
        log = {k: [] for k in modes}
        for step, index in enumerate(epoch):
            sample = batch(cache, index)
            i = e * len(epoch) + step
            for k, m in layers.items():
                optimizer = opt[k]
                optimizer.zero_grad(set_to_none=True)
                optimizer.param_groups[0]["lr"] = 0.0001 + 0.0019 * 0.5 * (
                    1 + math.cos(math.pi * i / (ids.shape[0] * len(epoch) - 1))
                )
                rho, ceiling = forward(m.matrices(), sample, k)
                (1 - rho.mean()).backward()
                grad = torch.linalg.vector_norm(m.weights.grad)
                assert 0 < float(grad) < math.inf and torch.isfinite(m.bias.grad).all()
                optimizer.step()
                log[k].append(
                    [*rho.detach().flatten().tolist(), float(grad), *ceiling.tolist()]
                )
        for k in modes:
            history[k].append(np.mean(log[k], axis=0).tolist())
        if e in (0, 5, 11, 17, 23):
            print(
                seed,
                modes,
                e + 1,
                "fit",
                {k: round(np.mean(history[k][-1][:6]), 4) for k in modes},
                round(time.monotonic() - start, 1),
                flush=True,
            )
    ans = {}
    for k, layer in layers.items():
        ans[k] = state(layer, opt[k], seed, k, history[k], root)
    return ans, dict(
        initial=init_hash, history=history, elapsed=time.monotonic() - start
    )
