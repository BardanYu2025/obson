"""Fixed reports. No model selection."""

from .tape import walk, N, scale
from .model import D
from .address import switched
import torch
import numpy as np


def generator(seed):
    return torch.Generator().manual_seed(seed)


def pair_questions(size, seed):
    # Extract TWO valid independent exchanges from a single unmodified synthetic tape.
    # Each change strictly reverses high/low order in its 8-bar segment.
    gen = generator(seed)
    groups = []
    n = 0
    for _ in range(128):
        x = walk(1024, gen).numpy()
        seg = x.reshape(-1, 8, 4)
        idx, y = switched(seg)
        alt = seg.copy()
        alt[idx] = y
        alt = alt.reshape(x.shape)
        ready = np.zeros(len(seg), bool)
        ready[idx] = True
        ready = ready.reshape(len(x), -1)
        early = ready[:, 1:2]
        late = ready[:, -2:-1]
        samples = np.flatnonzero(early.any(1) & late.any(1))
        if not len(samples):
            continue
        rows = np.arange(len(samples))
        e = early[samples].argmax(1) + 1
        l = late[samples].argmax(1) + N // 8 - 2
        base = x[samples].reshape(-1, N // 8, 8, 4)
        flip = alt[samples].reshape(base.shape)
        g = base[:, None].repeat(4, 1)
        for col, ids in enumerate((e, l)):
            for i in [2, 3] if col == 0 else [1, 3]:
                g[rows, i, ids] = flip[rows, ids]
        ans = []
        for ids in (e, l):
            u = g[rows, :, ids]
            ans.append(np.sign(u[:, :, :, 1].argmax(2) - u[:, :, :, 2].argmin(2)))
        groups.append((g.reshape(-1, 4, N, 4), np.stack(ans, -1), np.stack([e, l], 1)))
        n += len(rows)
        if n >= size:
            break
    if n < size:
        raise ValueError("not enough independent parents")
    a, b, loc = [torch.from_numpy(np.concatenate(t)[:size]) for t in zip(*groups)]
    assert (b.prod(-1).sum(1) == 0).all() and (b != 0).all()
    assert (a[..., ::3] == a[:, :1, :, ::3]).all()
    assert (scale(a) == scale(a)[:, :1]).all()
    return a, b.float(), loc


def reader(x, y, z):
    x, y, z = x.double(), y.double(), z.double()
    m = x.mean(0)
    x = x - m
    cov = x.T @ x
    p = torch.linalg.solve(
        cov + torch.eye(x.size(-1), dtype=x.dtype) * cov.diag().mean() * 0.001,
        x.T @ (y - y.mean(0)),
    )
    return ((z - m) @ p + y.mean(0)).float()


def ordered(train, test, targets, truth):
    y = truth.prod(-1)
    fit = reader(
        train, torch.cat([targets, targets.prod(-1, keepdim=True)], 1), test
    ).reshape(-1, 4, 3)
    p = fit[..., 2]
    a = fit[..., 0] * fit[..., 1]
    return dict(
        direct=float((p.sign() == y).float().mean()),
        all_four=int((p.sign() == y).all(1).sum()),
        each_side=float((fit[:, :, :2].sign() == truth).float().mean()),
        two_facts=int((a.sign() == y).all(1).sum()),
    )


def normal(x):
    return x / scale(x)[:, None, None]


@torch.no_grad()
def read(model, x, restore=True):
    mat = model.joint.matrices()

    def chunk(u):
        z = torch.cat(
            [
                torch.full((len(u), 1), float(N)),
                torch.full((len(u), 1), 100.0),
                scale(u)[:, None],
                model.encode(normal(u), mat),
            ],
            1,
        )
        z = (
            torch.frombuffer(bytearray(z.numpy().tobytes()), dtype=torch.float32)
            .clone()
            .reshape_as(z)
        )
        return z

    # Feed only a byte-roundtripped record to the decoder.
    z = torch.cat([chunk(u) for u in x.split(16)])
    if not restore:
        return z[:, 3:]
    y = torch.cat([model.restore(u) for u in z.split(16)])
    return z[:, 3:], y


@torch.no_grad()
def assess_order(model, bank, restore):
    (train, a, _), (test, b, loc) = bank
    tr = read(model, train.flatten(0, 1), False)
    res = read(model, test.flatten(0, 1), restore)
    state, y = res if restore else (res, None)
    o = ordered(tr, state, a.flatten(0, 1), b)
    if restore:
        rows = torch.arange(len(test))
        acc = []
        exact = []
        for i in (0, 1):

            def positions(x):
                sub = x.reshape(len(test), 4, N // 8, 8, 4)[rows, :, loc[:, i]]
                return sub[..., 1].argmax(-1), sub[..., 2].argmin(-1)

            h, l = positions(y)
            h0, l0 = positions(test)
            acc.append((h - l).sign())
            exact.append((h == h0) & (l == l0))
        o["decoded"] = int(((acc[0] * acc[1]) == b.prod(-1)).all(1).sum())
        o["all_locations"] = int((exact[0] & exact[1]).all(1).sum())
    return o


def ordered_raw(bank):
    (train, a, _), (test, b, _) = bank
    tr, te = [normal(t.flatten(0, 1)).flatten(1) for t in (train, test)]
    r = ordered(tr, te, a.flatten(0, 1), b)
    # Floating point cancellation can spuriously flip a score tied to zero, check the contrast.
    u = te.reshape(len(test), 4, -1)
    assert (u[:, 0] - u[:, 1] - u[:, 2] + u[:, 3]).abs().max() < 1e-5
    return r


def shifts(x):
    # One early/late upper wick, compensate with a different existing upper wick.
    j = torch.arange(len(x))
    k = torch.where(j % 2 == 0, (j // 2) % (N // 4), N - 1 - (j // 2) % (N // 4))
    wick = x[:, :, 1] - torch.maximum(x[:, :, 0], x[:, :, 3])
    wick[j, k] = -1
    m = wick.argmax(1)
    assert (wick[j, m] >= 1).all()
    a = x.clone()
    a[j, k, 1] += 1
    a[j, m, 1] -= 1
    assert torch.equal(scale(a), scale(x))
    return a


@torch.no_grad()
def retain(model, x):
    # Finite differences on a fixed-scale legal intervention; one number per parent.
    alt = shifts(x)
    q, bs, vs = model.joint.matrices()
    h = torch.cat(
        [
            model.hidden(normal(u))
            for u in torch.cat([x, alt]).split(2 if N == 512 else 16)
        ]
    )
    orig, mod = h.chunk(2)
    v = mod - orig
    energy = v.square().sum((1, 2))
    assert (energy > 0).all()
    v = q @ v
    trace = []
    for b in bs:
        v = v.reshape(len(v), -1, 2 * D) @ b
        trace.append(float((v.square().sum((1, 2)) / energy).mean()))
    c = model.joint.pack(h, (q, bs, vs))
    a, z = c.chunk(2)
    rr = (a - z).square().sum(1) / energy
    assert (rr <= 1.0001).all() and (rr >= 0).all()
    return dict(
        mean=float(rr.mean()),
        min=float(rr.min()),
        p10=float(rr.quantile(0.1)),
        early=float(rr[::2].mean()),
        late=float(rr[1::2].mean()),
        stages=trace,
        ratios=rr.tolist(),
    )


def prices(x, y):
    e = (x - y).abs()

    def turns(t):
        d = t[..., 3].diff()
        return (d[:, 1:] * d[:, :-1] < 0) * d[:, :-1].sign()

    a, b = turns(x), turns(y.round())
    return dict(
        mae=float(e.mean()),
        quote=float((e.amax(-1) < 0.5).float().mean()),
        early=float(e[:, : N // 4].mean()),
        late=float(e[:, -N // 4 :].mean()),
        recall=float(((a == b) & (a != 0)).sum() / (a != 0).sum()),
        false=float(((b != 0) & (a != b)).float().mean()),
        per=e.mean((1, 2)).tolist(),
    )
