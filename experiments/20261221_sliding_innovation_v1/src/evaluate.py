"""Synthetic-only tests. No market loader. Never train a probe on the test parents."""

import numpy as np
import torch
from torch.nn import functional as F
from .artificial import create, tape
from .batch import make, CFG
from .audit import verify, slide
from .grid import pack, unpack, turns


def challenge(n, kind, seed):
    # Opposite histories: EXACT same multiset, last 8 bars identical. Only order differs.
    g = torch.Generator().manual_seed(seed)
    zero = torch.zeros(n, 512)
    s = zero.clone()
    s[:, 407:455] = -1
    s[:, 455:503] = 1
    s[:, -1] = 1

    def sample(x):
        a = create(x if kind == "sign" else zero, zero if kind == "sign" else x, g)
        a[:, :, 2:] = torch.randn(n, 512, 2, generator=g).abs() * 0.43
        return make(a)

    a = sample(s)
    b = a.clone()
    b[:, 407:503] = a[:, 407:503].roll(48, 1)
    b[:, -1] = sample(-s)[:, -1]
    return torch.stack((a, b), 1).flatten(0, 1)


def transfer(n, seed, smooth):
    g = torch.Generator().manual_seed(seed)
    if smooth:
        t = (F.avg_pool1d(torch.randn(n, 2, 558, generator=g), 47, 1) * 6.85).tanh()
    else:
        t = (torch.rand(n, 2, 8, generator=g) * 2 - 1).repeat_interleave(64, 2)
    x = create(t[:, 0], t[:, 1], g)
    x[:, :, 2:] = torch.randn(n, 512, 2, generator=g).abs() * 0.43
    return make(x), t.view(n, 2, 8, 64).mean(-1).transpose(1, 2).numpy()


def centered(x):
    return x - x.mean(1, keepdims=True)


def ridge(z, y, test):
    x = z.reshape(-1, 4)
    scale = x.std(0).clip(1e-7)
    x = x / scale
    t = y.reshape(-1, 2)
    u = x - x.mean(0)
    w = np.linalg.solve(
        u.T @ u / len(u) + np.eye(4) * 0.001, u.T @ (t - t.mean(0)) / len(u)
    )
    return (test / scale - x.mean(0)) @ w + t.mean(0)


def rate(x):
    return 0.5 + 0.5 * np.sign(x)


def sample(n):
    return dict(
        calibration=transfer(CFG["calibration"], 285041, False),
        transfer=transfer(n, 285042, True),
        pairs={k: challenge(n, k, 285043 + i) for i, k in enumerate(("sign", "size"))},
        roll=make(tape(512, 285047)[:, :513]),
    )


def read(net, q):
    # Re-read from the deployed bytes, without access to the inverse.
    out = []
    for x in q.split(128):
        z = net(x).long().numpy()
        y = np.stack([unpack(pack(row)) for row in z])
        assert np.array_equal(y, z)
        out.append(y.reshape(-1, 8, 64, 4).mean(2))
    return np.vstack(out)


@torch.no_grad()
def evaluate(net, data, full):
    out = {}
    for k, rows in data["pairs"].items():
        pred = []
        for q in rows[: None if full else 1024].split(128):
            swap = q.clone()
            swap[:, -1] = q[torch.arange(len(q)) ^ 1, -1]
            z = net(torch.cat([q, swap])).long().numpy()
            # Restrict to one stored 2-coordinate address and a common learned linear functional.
            if full:
                z = np.stack([unpack(pack(row)) for row in z])
            a, b = np.split(z[:, -2, 2:], 2)
            d = (a - b).reshape(-1, 2, 2).sum(1)
            score = d @ net.score.weight.detach().double().numpy().flatten() / 128
            r = q[:, :, 0].double().numpy().reshape(-1, 2, 512)
            if k == "size":
                r = np.abs(r)
            rule = (r[:, 0, -1] - r[:, 1, -1]) * (
                r[:, 0, -33:-1] - r[:, 1, -33:-1]
            ).mean(1)
            pred.append(np.stack([rate(score), rate(rule), score, rule], 1))
        v = np.vstack(pred)
        out[k] = v[:, 0]
        out[k + "_fixed"] = v[:, 1]
        out[k + "_margin"] = v[:, 2]
        out[k + "_raw"] = v[:, 3]
    if not full:
        return out
    cal, answers = data["calibration"]
    test, truth = data["transfer"]
    reply = ridge(read(net, cal), answers, read(net, test))
    r = test[:, :, 0].double().numpy().reshape(-1, 8, 64)
    fixed = np.stack([r.mean(2), np.sqrt((r * r).mean(2))], 2)
    for name, v in (
        ("linear", reply),
        ("fixed", fixed),
        ("wrong", np.roll(reply, 4, 1)),
    ):
        # Which half of each independent 128-bar segment is higher? Four tests per parent.
        def halves(a):
            return a[:, 1::2] - a[:, ::2]

        for j, k in enumerate(("sign", "size")):
            out[name + "_" + k] = rate(
                halves(truth)[:, :, j] * halves(v)[:, :, j]
            ).mean(1)
    a = data["roll"]
    cols = []
    for x in a.split(64):
        old = x[:, :-1]
        q = slide(old)
        q[:, -1] = x[:, -1]
        size = verify(net, old, q)
        z = net(q)
        base = net(slide(old))
        d = z - base
        actual = q[:, -1] / 128
        other = net.difference(d[:, -2] / 128)
        price = net.fast(z / 128)
        truth = q / 128
        loss = (price - truth).square().mean((1, 2))
        t = turns(q[:, :, 0].double().cumsum(1).numpy(), 50)
        p = turns((price[:, :, 0].double().cumsum(1) * 1.28).numpy())
        cols.append(
            np.column_stack(
                (
                    size,
                    loss,
                    truth.square().mean((1, 2)),
                    (other - actual).square().mean(1),
                    actual.square().mean(1),
                    (d[:, -2].abs().sum(1) > 0).numpy(),
                    (t != 0).sum(1),
                    ((p == t) & (t != 0)).sum(1),
                    (t == 0).sum(1),
                    ((p != 0) & (t == 0)).sum(1),
                    (z - net(old) - d).abs().sum((1, 2)),
                    d.abs().sum((1, 2)),
                )
            )
        )
    for k, v in zip(
        (
            "bytes",
            "price_mse",
            "price_zero",
            "delta_mse",
            "delta_zero",
            "changes",
            "turns",
            "hits",
            "noturn",
            "false",
            "transport_l1",
            "innovation_l1",
        ),
        np.vstack(cols).T,
    ):
        out[k] = v
    return out
