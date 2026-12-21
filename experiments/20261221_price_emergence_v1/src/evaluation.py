"""Every neural test here is artificial. Raw signed coordinates after pack/unpack only."""

import torch
import numpy as np
from .artificial import create, tape, clean, challenge, select
from .check import apply, margin, strength
from .data import CFG, prices, code
from .lattice import encode
from .objective import missing


def draw(n, seed, smooth):
    # Neither the drift nor the volatility schedule is fed to model training.
    # Both schedules are independent. Testing changes the schedule and removes the wick clue.
    g = torch.Generator().manual_seed(seed)
    if smooth:
        raw = torch.randn(n, 2, 512 + 46, generator=g)
        t = (torch.nn.functional.avg_pool1d(raw, 47, 1) * 6.85).tanh()
    else:
        t = 2 * (torch.rand(n, 2, 8, generator=g).argsort(2) < 4).float() - 1
        t = t.repeat_interleave(64, 2)
    x = create(t[:, 0], t[:, 1], g)
    x[:, :, 2:] = torch.randn(n, 512, 2, generator=g).abs() * 0.43
    return clean(x), t.reshape(n, 2, 8, 64).mean(3).transpose(1, 2).numpy()


def target(x):
    r = x[:, :, 0].numpy().astype(float).reshape(-1, 8, 64)
    return np.stack([r.mean(-1), np.sqrt((r * r).mean(-1))], 2)


def read(z):
    # Fixed linear reduction of each 64-bar group. No recovered prices.
    return z.reshape(len(z), 8, 64, 4).mean(2) / 160


def linear(z, y, test):
    # Four coefficients per question, common across the eight positions.
    a = read(z).reshape(-1, 4)
    t = y.reshape(-1, 2)
    center = a.mean(0)
    s = a.std(0).clip(1e-7)
    x = (a - center) / s
    r = np.linalg.solve(
        x.T @ x / len(x) + np.eye(4) * 0.001, x.T @ (t - t.mean(0)) / len(x)
    )
    return (read(test) - center) / s @ r + t.mean(0)


def clockless(n):
    q = tape(3 * n, 912724)[:, :512]
    p = prices(q)
    m = np.broadcast_to(np.arange(512) // 8 % 2 == 0, p.shape[:2])
    v = strength(p)
    return encode(p, m), margin(v[:, 1::2], True), margin(v[:, ::2], True)


def synthetic():
    x, y = draw(CFG["calibration"], 880217, False)
    probes = (code(x).numpy(), y)
    triples = []
    for i in range(CFG["clean_triples"] // 128):
        x, y = draw(384, 760081 + i, True)
        triples.append((code(x).numpy(), y, target(x)))
    legacy = {}
    for i, name in enumerate(["trend", "power"]):
        v = torch.stack(challenge(CFG["legacy"], 619320 + i, name), 1).flatten(0, 1)
        legacy[name] = code(v).numpy()
    n = CFG["legacy"]
    paths = tape(n, 991407)
    shifts = [clean(paths[:, i : i + 512]) for i in range(8)]
    qs = code(torch.cat(shifts)).numpy().reshape(8, n, 512, 4)
    blank = []
    other = clean(tape(n, 991408)[:, :512])
    for w in CFG["widths"]:
        m = select(n, 73768 + w, w)
        blank.append(
            (w, m, code(torch.cat([shifts[0], other]), m.repeat(2, 1)).numpy())
        )
    return (
        probes,
        tuple(np.concatenate(v) for v in zip(*triples)),
        clockless(CFG["hidden_triples"]),
        legacy,
        (shifts, qs, blank),
    )


def acc(p, t):
    return 0.5 + 0.5 * np.sign(p) * np.sign(t)


def shifted(a):
    b = a.copy()
    b[::3] = np.roll(b[::3], 4, axis=1)
    return margin(b, True)


def triples(quiz, raw, projected, ref):
    scores = {}
    direct = margin(raw)
    truths = []
    for j, k in enumerate(["signed", "vol"]):
        t = margin(quiz[:, :, j], True)
        assert np.all(t != 0)
        truths.append(t)
        values = projected[:, :, j]
        scores["cos_" + k] = acc(direct, t)
        scores["linear_" + k] = acc(margin(values, True), t)
        scores["wrong_" + k] = acc(shifted(values), t)
        scores["rule_" + k] = acc(margin(ref[:, :, j], True), t)
    scores["clash"] = (truths[0] * truths[1] < 0).astype(float)
    return scores


def packed(net, q):
    return np.concatenate(
        [
            apply(net, a, i == 0)
            for i, a in enumerate(np.array_split(q, (len(q) + 63) // 64))
        ]
    )


def ratio(hit, mask):
    return hit.sum(1) / mask.sum(1).clip(min=1)


def turns(y):
    a, b = y[:, 1:-1, 0], y[:, 2:, 0]
    return ((a * b < 0) & (abs(a) > 0.25) & (abs(b) > 0.25)) * np.sign(a)


@torch.no_grad()
def pricescore(net, z, history):
    shifts, qs, blank = history
    result = {}
    for i, x in enumerate(shifts):
        a = x.numpy()
        cur = torch.from_numpy(z if i == 0 else packed(net, qs[i])).float().flatten(1)
        y = net.simple(cur).numpy()
        t, r = turns(a), turns(y)
        good = (t == r) & (t != 0)
        if i == 0:
            prev = cur
            stable = good[:, 7:].copy()
            real = t[:, 7:]
            result.update(
                local_mse=np.square(y - a).mean((1, 2)),
                local_zero=np.square(a).mean((1, 2)),
                path_mse=np.square((y[:, :, 0] - a[:, :, 0]).cumsum(1)).mean(1),
                path_zero=np.square(a[:, :, 0].cumsum(1)).mean(1),
                recall=ratio(good, t != 0),
                false=ratio((t == 0) & (r != 0), t == 0),
                invalid=(y[:, :, 2:] < 0).any(2).mean(1),
            )
        else:
            assert np.array_equal(real, t[:, 7 - i : 510 - i])
            stable &= good[:, 7 - i : 510 - i]
            if i == 1:
                gt = np.concatenate([shifts[0][:, 0].numpy(), a[:, -1]], 1)
                result.update(
                    delta_mse=np.square(net.edge(cur - prev).numpy() - gt).mean(1),
                    delta_zero=np.square(gt).mean(1),
                )
    result["stable"] = ratio(stable, real != 0)
    for w, m, q in blank:
        curr, other = torch.from_numpy(packed(net, q)).float().flatten(1).chunk(2)
        for key, vals in [("pin", curr), ("swapped", other)]:
            result[f"{key}_{w}"] = missing(net, vals, shifts[0], ~m, w).numpy()
    return result


@torch.no_grad()
def evaluate(net, data, final):
    cal, (q, label, rule), (partial, t, r), old, hist = data
    net.eval()
    size = len(q)
    z = packed(net, q[:size])
    proj = linear(packed(net, cal[0]), cal[1], z)
    scores = triples(label[:size], z, proj, rule[:size])
    k = len(partial)
    scores.update(
        hidden=acc(margin(packed(net, partial[:k])), t[: k // 3]),
        hidden_rule=acc(r[: k // 3], t[: k // 3]),
    )
    for name, qold in old.items():
        scores[name] = acc(margin(packed(net, qold)), 1)
    if final:
        scores.update(pricescore(net, packed(net, hist[1][0]), hist))
    assert all(np.isfinite(v).all() for v in scores.values())
    return {k: float(v.mean()) for k, v in scores.items()}, scores
