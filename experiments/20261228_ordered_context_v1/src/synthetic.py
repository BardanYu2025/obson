"""Paired CPU-only screen. No market arguments."""

import hashlib
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from checks import seal, ROOT, ensure
from trial import (
    build,
    optim,
    step,
    walk,
    target,
    digest,
    inputs,
    SEEDS,
    STEPS,
    BATCH,
    N,
    serialize,
    label,
    interaction,
    mirrors,
)
from measure import Axis, train, targets, remote, standard, GROUPS, ridge
from score import probe, score_price


def replay(seed, parent):
    net, head = build(seed)
    ensure([digest(net), digest(head)] == parent["initial"], "parent initialization")
    cal = target(inputs(walk(4096, seed + 10000))[0])
    mu = cal.mean(0, keepdim=True)
    unit = (cal - mu).square().mean((0, 3, 4), keepdim=True).sqrt()
    pair = optim(net, head)
    h = hashlib.sha256()
    for t in range(1, STEPS + 1):
        w = walk(BATCH, seed * 100000 + t)
        h.update(w.numpy().tobytes())
        x = inputs(w)[0]
        step(net, head, pair, x, (target(x) - mu) / unit, t, False)
        if t % 512 == 0:
            print(seed, "replay", t, file=sys.stderr, flush=True)
    ensure(h.hexdigest() == parent["addresses"], "parent order")
    return net.eval().requires_grad_(False)


@torch.no_grad()
def encode(net, mats, q):
    return torch.cat(
        [
            serialize(
                net.record(
                    100 * torch.exp(a.double() / 1e4), torch.full((len(a),), N), mats
                )
            )
            for a in q.split(128)
        ]
    )


@torch.no_grad()
def decode(net, mats, z):
    return torch.cat(
        [(1e4 * torch.log(net.recover(a, mats) / 100)).float() for a in z.split(128)]
    )


def triples(q):
    a, b, c = F.normalize(q.double(), dim=1).reshape(-1, 3, q.shape[1]).unbind(1)
    return (a * (b - c)).sum(-1)


def rankings(true, pred):
    def ask(y):
        parts = y.split(GROUPS, dim=1)
        return torch.stack([triples(parts[i]) for i in (0, 2, 4)], 1)

    q, a = ask(true), ask(pred)
    hi, lo = q.max(1), q.min(1)
    mask = (hi.values >= 0.1) & (lo.values <= -0.1)
    idx = torch.arange(len(q))[mask]
    diff = a[idx, hi.indices[mask]] - a[idx, lo.indices[mask]]
    both = (a[idx, hi.indices[mask]] > 0) & (a[idx, lo.indices[mask]] < 0)
    return dict(
        support=int(mask.sum()),
        parents=len(mask),
        both=both.double().mean().item(),
        each=(q * a > 0).double().mean(0).tolist(),
        mean_score_change=diff.mean().item(),
        forced_mse=q.var(1, unbiased=False).mean().item(),
    )


def evaluate(read, q, t):
    x = read["fit"]
    y = torch.cat((targets(t["fit"]), remote(t["fit"])), 1)
    co = ridge(x, y)

    def predict(key):
        return (read[key].double() - x.double().mean(0)) @ co + y.double().mean(0)

    def loss(a, b):
        return float(a.square().sum() / b.square().sum().clamp_min(1e-24))

    y2 = torch.cat((targets(t["test"]), remote(t["test"])), 1).double()
    sizes = GROUPS + [32, 32]
    ok = [
        loss(u, v)
        for u, v in zip(
            (predict("test") - y2).split(sizes, 1),
            (y2 - y.double().mean(0)).split(sizes, 1),
            strict=True,
        )
    ]
    r = rankings(targets(t["triples"]), predict("triples")[:, : sum(GROUPS)])

    def delta(a):
        return interaction(a[:, -32:].reshape(-1, 4, 8, 4)[..., 3])

    true = delta(remote(t["mirrors"]).double())
    estimate = delta(predict("mirrors"))
    return dict(
        original=ok[:6],
        fresh=ok[-2:],
        fresh_mean=sum(ok[-2:]) / 2,
        interaction=loss(estimate - true, true),
        ranking=r,
        bridge=probe(read["fit"], read["test"], label(q["fit"]), label(q["test"])),
    )


def verdict(results):
    ref = results["native"]
    m = results["trained"]
    controls = [results[k] for k in ("native", "fixed", "shuffled")]

    def price(v):
        a, b = v["price"], ref["price"]
        return (
            v["inverse"] < 1e-5
            and all(i <= 1.05 * j for i, j in zip(a["mae"], b["mae"]))
            and all(i >= max(0.95, j - 0.01) for i, j in zip(a["joint"], b["joint"]))
            and a["recall"] >= b["recall"] - 0.01
            and a["false"] <= b["false"] + 0.01
        )

    eq = max(abs(x / y - 1) for x, y in zip(results["linear"]["fresh"], ref["fresh"]))
    checks = dict(
        rotate=eq < 1e-4,
        price=all(
            price(results[k]) for k in ("linear", "fixed", "shuffled", "trained")
        ),
        original=all(
            all(x < y for x, y in zip(m["original"], v["original"])) for v in controls
        ),
        scales=m["ranking"]["support"] >= 100
        and m["ranking"]["both"] > 0.5
        and m["ranking"]["both"] >= ref["ranking"]["both"] - 0.01,
        fresh=all(
            all(x <= 1.01 * y for x, y in zip(m["fresh"], v["fresh"]))
            and m["fresh_mean"] <= 0.95 * v["fresh_mean"]
            for v in controls
        ),
        intervention=m["interaction"] < 0.95
        and all(m["interaction"] <= 0.95 * v["interaction"] for v in controls),
        bridge=m["bridge"]["balanced"] >= ref["bridge"]["balanced"] + 0.02
        and m["bridge"]["board_all"] >= ref["bridge"]["board_all"]
        and all(m["bridge"]["balanced"] > v["bridge"]["balanced"] for v in controls),
    )
    return checks, eq


def write_read(zs, pairs, out, linear):
    saved = {
        k: serialize(
            torch.cat(
                (
                    v[:, :3],
                    Axis.write((v[:, 3:] - out["avg"]) / out["rms"], pairs, linear),
                ),
                1,
            )
        )
        for k, v in zs.items()
    }
    content = {k: v[:, 3:] for k, v in saved.items()}
    back = Axis.restore(content["test"], pairs, linear) * out["rms"] + out["avg"]
    return content, torch.cat((saved["test"][:, :3], back), 1)


def run(seed, folder):
    stamp = seal()
    ensure(seed in SEEDS, "seed")
    parent = json.loads((ROOT / "configs/parent.json").read_text())[str(seed)]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = replay(seed, parent)
    torch.save(net.state_dict(), folder / "parent.pt")
    old = digest(net)
    net = build(seed)[0]
    net.load_state_dict(
        torch.load(folder / "parent.pt", weights_only=True, map_location="cpu")
    )
    net.eval().requires_grad_(False)
    ensure(digest(net) == old, "parent restore")
    mats = net.joint.matrices()
    q = dict(
        fit=walk(4096, seed + 30000),
        test=walk(4096, seed + 40000),
        triples=walk(4095, seed + 90000),
    )
    m = mirrors(q["test"][:1024]).flatten(0, 1)
    q["mirrors"] = m - m[:, :1, :1]
    t = {k: inputs(v)[0] for k, v in q.items()}
    zs = {k: encode(net, mats, v) for k, v in q.items()}
    plain = {k: v[:, 3:] for k, v in zs.items()}
    pred = decode(net, mats, zs["test"])
    ref = evaluate(plain, q, t)
    ref.update(
        price=score_price(pred, q["test"]),
        inverse=0,
        drift=0,
        direction=float(
            (
                (pred[..., 3] - pred[..., 0]).round().sign()
                == (q["test"][..., 3] - q["test"][..., 0]).sign()
            )
            .float()
            .mean()
        ),
    )
    for k in ["price", "bridge"]:
        for name, v in ref[k].items():
            ensure(
                np.allclose(
                    v,
                    parent["price" if k == "price" else "transfer"][name],
                    rtol=0,
                    atol=1e-6,
                ),
                "bridge mismatch " + name,
            )
    arm = {
        "native": ref,
        "raw": evaluate({k: x.flatten(1) for k, x in t.items()}, q, t),
    }
    rows = walk(16384, seed + 50000)
    z = encode(net, mats, rows)[:, 3:]
    avg = z.mean(0)
    rms = (z - avg).square().mean().sqrt()
    response = torch.cat([targets(inputs(u)[0]) for u in rows.split(256)])
    y = standard(response)
    receipt = {}
    for job in ("fixed", "shuffled", "trained"):
        print(seed, job, file=sys.stderr, flush=True)
        block, d = train((z - avg) / rms, y, seed, job)
        receipt[job] = d
        path = folder / (job + ".pt")
        torch.save(dict(chart=block.state_dict(), avg=avg, rms=rms), path)
        out = torch.load(path, weights_only=True, map_location="cpu")
        restored = Axis()
        restored.load_state_dict(out["chart"])
        with torch.no_grad():
            pairs = restored.matrices()
            for name in ["linear", "fixed"] if job == "fixed" else [job]:
                content, record = write_read(zs, pairs, out, name == "linear")
                a = evaluate(content, q, t)
                recovered = decode(net, mats, record)
                a.update(
                    price=score_price(recovered, q["test"]),
                    inverse=float(
                        (
                            (record[:, 3:] - plain["test"]).norm(dim=1)
                            / plain["test"].norm(dim=1).clamp_min(1e-30)
                        ).max()
                    ),
                    drift=float((recovered - pred).abs().max()),
                    direction=float(
                        (
                            (recovered[..., 3] - recovered[..., 0]).round().sign()
                            == (q["test"][..., 3] - q["test"][..., 0]).sign()
                        )
                        .float()
                        .mean()
                    ),
                )
                arm[name] = a
    ensure(
        old == digest(net)
        and all(
            len({v[key] for v in receipt.values()}) == 1
            for key in ["addresses", "init"]
        ),
        "paired",
    )
    checks, eq = verdict(arm)
    return dict(
        release=stamp,
        seed=seed,
        price_digest=old,
        pair=receipt,
        results=arm,
        checks=checks,
        rotation_difference=eq,
    )


if __name__ == "__main__":
    s = int(sys.argv[1])
    folder = ROOT / "runs" / str(s)
    folder.mkdir(exist_ok=False, parents=True)
    print(json.dumps(run(s, folder), allow_nan=False, indent=2))
