"""Synthetic stress test of a local derivative objective. No real data."""

import torch as t
import json, sys
from .toy import (
    build,
    draw,
    grad,
    N,
    B,
    M,
    CUTS,
    STEPS,
    record,
    evaluate,
    maker,
    fingerprint,
    loss,
    OUT,
)
from .probe import inspect, intervene
from hashlib import sha256

META = json.loads((OUT.parents[1] / "configs/protocol.json").read_text())


def response(x, hard, backup, ok, sign):
    # Each scalar output has its own independent Rademacher sign.
    count = x.shape[0]
    i = t.arange(N)
    age = i[:, None] - i
    valid = age >= 0
    w = valid * (1 / (i[:, None] + 1) + 1 / (N - i)) / (2 * N)
    pred = t.where(ok[:, :, None], hard, backup)
    pred = pred.reshape(count, N, N, 4)[:, i[:, None], age.clamp_min(0)]
    eps = sign * w.sqrt()[None, :, :, None]
    # dH/du = +1, dL/dl = -1. The open and close do not move.
    tgt = t.stack([eps[:, :, :, 1], -eps[:, :, :, 2]], -1).sum(1)
    vjp = t.autograd.grad((pred * eps).sum(), x, create_graph=True, retain_graph=True)[
        0
    ]
    diff = vjp[:, :, 2:] - tgt
    return diff.square().sum((1, 2)).mean() / 2


def batch(net, data, sign):
    x, q, a = data
    x = x[:B].detach().requires_grad_()
    saved = net[0](x, a[:B])
    result = net[1](saved.flatten(0, 1))
    main, length = loss(result, q[:B], a[:B], saved)
    loc = response(x, result[2], result[3], result[1], sign)
    return main + META["beta"] * length, loc


def measure(seed, arm):
    assert arm in ("control", "response") and seed in (381, 382)
    rng, aux = maker(seed + 1000), maker(seed + 7100)
    net = build(seed)
    ini = fingerprint(net)
    opt = t.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0)
    lr = t.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00005)
    metrics = {0: evaluate(net)}
    path, noise = sha256(), sha256()
    gradients = []
    for step in range(1, STEPS + 1):
        data = draw(B + M, rng)
        for val in data:
            path.update(val.numpy().tobytes())
        sign = t.randint(0, 2, (B, N, N, 4), generator=aux) * 2.0 - 1
        noise.update(sign.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        price, loc = batch(net, data, sign)
        extra = 0.4 * loc
        if step == 1 or step in CUTS:
            g, h = grad(price, net[0]), grad(extra, net[0])
            gradients.append(
                dict(
                    step=step,
                    price=g.norm().item(),
                    aux=h.norm().item(),
                    cosine=float(t.nn.functional.cosine_similarity(g, h, dim=0)),
                    response_loss=loc.item(),
                )
            )
        # control performs the same graph traversal, with zero response coefficient
        (price + (1.0 if arm == "response" else 0.0) * extra).backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step in CUTS:
            metrics[step] = evaluate(net)
            print(
                seed,
                arm,
                step,
                metrics[step]["joint"],
                metrics[step]["far"],
                flush=True,
            )
    orig = META[str(seed)]
    assert (ini, path.hexdigest()) == (orig["initial"], orig["stream"])
    check = inspect(net)
    fresh = intervene(net, 7103)
    record(
        f"{arm}-{seed}",
        dict(
            seed=seed,
            arm=arm,
            initial=ini,
            stream=path.hexdigest(),
            signs=noise.hexdigest(),
            final=fingerprint(net),
            original_parameter_match=fingerprint(net) == orig["final"],
            metrics=metrics,
            audit=check,
            extra=fresh,
            gradients=gradients,
        ),
    )


def decide():
    result = {}
    for seed in (381, 382):
        a, b = [
            json.loads((OUT / f"{arm}-{seed}.json").read_text())
            for arm in ("control", "response")
        ]
        assert (
            all(a[k] == b[k] for k in ("initial", "stream", "signs"))
            and a["metrics"]["0"] == b["metrics"]["0"]
        )
        x, y = [r["metrics"][str(STEPS)] for r in (a, b)]
        screen = {}
        for name, key in (("old", "shadow"), ("new", "extra")):
            shadow = lambda r: r["audit"][key] if key == "shadow" else r[key]
            screen[name] = all(
                v["localized"] >= 0.5 and v["localized"] - u["localized"] >= 0.2
                for u, v in zip(shadow(a), shadow(b))
            )
        screen["price"] = (
            y["length"] >= 0.9
            and y["joint"] >= max(0.5, x["joint"] - 0.02)
            and y["far"] >= max(0.4, x["far"] - 0.02)
        )
        screen["turn"] = (
            y["recall"] >= x["recall"] - 0.02 and y["false"] <= x["false"] + 0.02
        )
        screen["shape"] = all(
            z["pair_order"] >= 0.8 for z in b["audit"]["contrast"].values()
        )
        result[seed] = screen
    decision = all(all(z.values()) for z in result.values())
    record("decision", dict(checks=result, candidate=decision))
    print(result, decision)


if __name__ == "__main__":
    t.set_num_threads(1)
    if sys.argv[1] == "decision":
        decide()
    else:
        measure(int(sys.argv[1]), sys.argv[2])
