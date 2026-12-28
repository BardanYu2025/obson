"""Run the two paired arms on generated walks. Never accepts market files or weights."""

import sys
import json
import numpy as np
import torch
from checks import ensure, seal
from trial import (
    SEEDS,
    STEPS,
    BATCH,
    K,
    N,
    build,
    digest,
    inputs,
    label,
    mirrors,
    interaction,
    pieces,
    target,
    optim,
    serialize,
    step,
    walk,
)

CAL = 4096
SIZE = 4096


def cp(x):
    return x.detach().double().numpy()


def ratio(x, y):
    return float(x.double().square().sum() / y.double().square().sum().clamp_min(1e-24))


def stats(x):
    return [float(x.mean()), float(x[:, :8].mean()), float(x[:, -8:].mean())]


def turns(v):
    d = torch.sign(v[:, 1:, 3] - v[:, :-1, 3])
    return d[:, :-1] * (d[:, :-1] * d[:, 1:] < 0)


def score_price(y, q):
    err = (y - q).abs()
    ok = err.amax(2) < 0.5
    a, b = turns(q), turns(y.round())
    mask = a != 0
    return dict(
        mae=stats(err),
        joint=stats(ok.float()),
        exact_windows=float(ok.all(1).float().mean()),
        worst=float(ok.float().mean(0).min()),
        recall=float((a[mask] == b[mask]).float().mean()),
        false=float((b[~mask] != 0).float().mean()),
    )


def probe(train, test, y, t):
    # Single fixed linear fit for all 16 columns; tie=0 is a valid third value in regression.
    train, test, y, t = map(cp, (train, test, y, t))
    xmean = train.mean(0)
    train = train - xmean
    gram = train.T @ train
    avg = y.mean(0)
    fit = np.linalg.solve(
        gram + np.eye(len(gram)) * np.trace(gram) * 0.001 / len(gram),
        train.T @ (y - avg).reshape(len(y), -1),
    )
    logit = ((test - xmean) @ fit).reshape(t.shape) + avg
    decision = np.sign(logit)
    yes, no = t > 0, t < 0
    ba = float(((decision[yes] > 0).mean() + (decision[no] < 0).mean()) / 2)

    def board(g):
        f = g.astype(np.int64)
        return (f * f.transpose(0, 2, 1)).sum((1, 2)) // 2

    flip = yes.astype(np.int64) @ no.transpose(0, 2, 1)
    correct = (yes & (decision > 0)).astype(np.int64) @ (no & (decision < 0)).transpose(
        0, 2, 1
    )
    count = board(flip)
    mask = count > 0
    ensure(bool(mask.any()), "no boards")
    return dict(
        balanced=ba,
        board_all=float((board(correct)[mask] / count[mask]).mean()),
        boards=int(count.sum()),
        parents=int(mask.sum()),
        positive=int(yes.sum()),
        negative=int(no.sum()),
        ties=int((t == 0).sum()),
    )


@torch.no_grad()
def encode(net, rows, decode=False):
    mats = net.joint.matrices()
    records, prices = [], []
    for q in rows.split(128):
        # Independent materialization. Model.record expects absolute quotes.
        z = serialize(
            net.record(
                100 * torch.exp(q.double() / 1e4), torch.full((len(q),), N), mats
            )
        )
        if decode:
            prices.append((torch.log(net.recover(z, mats) / 100) * 1e4).float())
        records.append(z[:, 3:])
    return torch.cat(records), torch.cat(prices) if decode else None


def read(head, records, unit, offset):
    return head(records).reshape(-1, 2, 3, K, K) * unit + offset


def unit_stats(x):
    t = target(inputs(x)[0])
    mu = t.mean(0, keepdim=True)
    std = (t - mu).square().mean((0, 3, 4), keepdim=True).sqrt()
    ensure(bool((std > 0).all()), "constant calibration")
    return std, mu


@torch.no_grad()
def score(net, head, cal, q, unit, offset):
    t = target(inputs(q)[0])
    z, y = encode(net, q, True)
    pred = read(head, z, unit, offset)
    error = pred - t

    # D = row+column part + centred part. No physical information is added here.
    def metrics(g):
        return [ratio(error[:, i, g], t[:, i, g] - offset[:, i, g]) for i in range(2)]

    raw = [
        ratio(error[:, i, :2].sum(1), t[:, i, :2].sum(1) - offset[:, i, :2].sum(1))
        for i in range(2)
    ]
    natural_zone = [ratio(error[:, i, 1], t[:, i, 1]) for i in range(2)]
    # Inspect the intervention only after optimizing. Never add such samples to training.
    variants = mirrors(q[:1024]).flatten(0, 1)
    rebased = variants - variants[:, 0:1, 0:1]
    z4, _ = encode(net, rebased)
    v = interaction(read(head, z4, unit, offset)[:, 1].reshape(-1, 4, 3, K, K))
    tr = interaction(pieces(inputs(rebased)[0], N).reshape(-1, 4, 3, K, K))
    mixed = [ratio(v[:, j] - tr[:, j], tr[:, j]) for j in (1, 2)]
    fit, _ = encode(net, cal)
    return dict(
        price=score_price(y, q),
        marginal=metrics(0),
        zone=metrics(1),
        natural_zone=natural_zone,
        process=metrics(2),
        distance=raw,
        mixed_zone_process=mixed,
        transfer=probe(fit, z, label(cal), label(q)),
    )


def evaluate(seed):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    unit, offset = unit_stats(walk(CAL, seed + 10000))
    monitor = walk(256, seed + 20000)
    cal = walk(CAL, seed + 30000)
    test = walk(SIZE, seed + 40000)
    y, t = label(cal), label(test)
    result = dict(
        seed=seed,
        scale=unit.flatten().tolist(),
        arms={},
        raw=probe(inputs(cal)[0].flatten(1), inputs(test)[0].flatten(1), y, t),
    )
    old = None
    for arm in ("price", "joint"):
        net, head = build(seed)
        start = [digest(net), digest(head)]
        if old is not None:
            ensure(start == old, "initialization")
        old = start
        pair = optim(net, head)
        history = []
        shadow = []
        samples = []
        import hashlib

        sha = hashlib.sha256()
        for n in range(1, STEPS + 1):
            q = walk(BATCH, seed * 100000 + n)
            sha.update(q.numpy().tobytes())
            x = inputs(q)[0]
            row = step(
                net,
                head,
                pair,
                x,
                (target(x) - offset) / unit,
                n,
                arm == "joint",
                shadow,
            )
            samples.append(row)
            if n == 1 or n % 512 == 0:
                z, price = encode(net, monitor, True)
                with torch.no_grad():
                    residual = (
                        read(head, z, unit, offset) - target(inputs(monitor)[0])
                    ) / unit
                    history.append(
                        dict(
                            step=n,
                            price=score_price(price, monitor),
                            relation=residual.square().mean((0, 1, 3, 4)).tolist(),
                        )
                    )
                print(
                    seed,
                    arm,
                    n,
                    history[-1]["price"]["mae"][0],
                    file=sys.stderr,
                    flush=True,
                )
        data = torch.stack(samples)
        audit = dict(
            mean=data.mean(0).tolist(),
            peak_budget=float(data[:, 2].amax()),
            worst_price_dot=float(data[:, 3].abs().max()),
            worst_extra_relation_dot=float(data[:, 4].max()),
            uphill_price_steps=int((data[:, 6] > 0).sum()),
        )
        result["arms"][arm] = dict(
            initial=start,
            addresses=sha.hexdigest(),
            trajectory=history,
            shadow=shadow,
            audit=audit,
            **score(net, head, cal, test, unit, offset),
        )
    a, b = result["arms"].values()
    ensure(a["addresses"] == b["addresses"], "walk order")
    result["checks"] = verdict(a, b)
    return result


def verdict(a, b):
    old, new = a["price"], b["price"]
    gain = b["transfer"]["balanced"] - a["transfer"]["balanced"]
    steps = b["audit"]
    return dict(
        guard=steps["peak_budget"] <= 0.251
        and steps["worst_price_dot"] < 0.001
        and steps["worst_extra_relation_dot"] < 0.001,
        price=all(y <= x * 1.05 for x, y in zip(old["mae"], new["mae"]))
        and min(new["joint"]) >= 0.95
        and all(y >= x - 0.01 for x, y in zip(old["joint"], new["joint"]))
        and new["recall"] >= old["recall"] - 0.01
        and new["false"] <= old["false"] + 0.01,
        learned=all(y < min(x, 1) for x, y in zip(a["distance"], b["distance"]))
        and all(y < min(x, 1) for x, y in zip(a["natural_zone"], b["natural_zone"]))
        and all(y < min(x, 1) for x, y in zip(a["process"], b["process"])),
        transfer=gain >= 0.02
        and b["transfer"]["board_all"] >= a["transfer"]["board_all"],
        diagnostic=any(
            y < min(0.9, 0.8 * x)
            for x, y in zip(a["mixed_zone_process"], b["mixed_zone_process"])
        ),
    )


if __name__ == "__main__":
    stamp = seal()
    seed = int(sys.argv[1])
    ensure(seed in SEEDS and len(sys.argv) == 2, "synthetic seed")
    print(
        json.dumps(
            dict(release=stamp, results=evaluate(seed)), allow_nan=False, indent=2
        )
    )
