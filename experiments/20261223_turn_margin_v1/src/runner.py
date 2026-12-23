"""Does small-move protection change the cost of learning local wick responses?"""

import time, sys, json
from hashlib import sha256
import torch as t
from .balance import Step, assign, gradients, align, w
from .response import META, response
from .toy import (
    N,
    B,
    M,
    STEPS,
    CUTS,
    ARMS,
    SEEDS,
    OUT,
    build,
    maker,
    draw,
    record,
    fingerprint,
    evaluate,
    loss,
)
from .probe import inspect, intervene, decode


def edge_cost(d, err):
    # No target or adaptive weight reaches the decoder. Padded elements have exactly zero mass.
    base = w[:, 1:] / w[:, 1:].sum() / len(err)
    scale = (base * err.detach().abs()).sum().clamp_min(1e-6)
    bw = base / (d.abs() + scale)
    bw = bw / bw.expand_as(err).sum()
    val = err.abs() / (1 + err.abs())
    return (val * base).sum(), (val * bw).sum(), scale


def bundle(net, data, sign):
    x, q, a = [v[:B] for v in data]
    x = x.detach().requires_grad_()
    z = net[0](x, a)
    r = net[1](z.flatten(0, 1))
    price, length = loss(r, q, a, z)
    j = response(x, r[2], r[3], r[1], sign)
    ok = align(r[1][..., None])[..., 0]
    both = ok[:, :, 1:] & ok[:, :, :-1]
    c0 = align(r[2])[..., 3]
    c1 = align(r[3])[..., 3]
    d = q[:, None, :, 3].diff(dim=2)
    pred = t.where(both, c0.diff(dim=2), c1.diff(dim=2))
    u, m, s = edge_cost(d, pred - d)
    return [price + META["beta"] * length, j, u, m], s


@t.no_grad()
def failures(net):
    # Separate withheld artificial population, diagnostic only.
    stats = t.zeros(4, 6, dtype=t.int64)
    for key in META["blind"]:
        x, q, a = draw(192, maker(key))
        _, p, ok = decode(net, x, a, N)
        d = q[:, :, 3].diff(dim=1)
        u = p[:, :, 3].diff(dim=1)
        t0 = d[:, 1:] * d[:, :-1] < 0
        t1 = (u[:, 1:] * u[:, :-1] < 0) & ok[:, None]
        risk = t.minimum(d[:, 1:].abs(), d[:, :-1].abs())
        idx = t.bucketize(risk, t.tensor([0.05, 0.15, 0.5]))
        for i in range(4):
            k = idx == i
            stats[i] += t.tensor(
                [
                    int(z[k].sum())
                    for z in (t0, t0 & ~t1, ~t0, ~t0 & t1, ~ok[:, None].expand_as(k), k)
                ]
            )
    return stats.tolist()


def measure(seed, arm):
    start = time.monotonic()
    assert arm in ARMS and seed in SEEDS and STEPS == META["steps"]
    rng, aux = maker(seed + 1000), maker(seed + 7100)
    net = build(seed)
    initial = fingerprint(net)
    ref = META[str(seed)]
    assert initial == ref["initial"]
    size = sum(p.numel() for p in net.parameters())
    opt = Step(size, STEPS)
    path, noise = sha256(), sha256()
    metrics = {0: evaluate(net)}
    curves = {}
    traces = []
    edge = 3 if arm.endswith("margin") else 2 if arm.endswith("uniform") else None
    for step in range(1, STEPS + 1):
        data = draw(B + M, rng)
        for val in data:
            path.update(val.numpy().tobytes())
        sign = t.randint(0, 2, (B, N, N, 4), generator=aux) * 2.0 - 1
        noise.update(sign.numpy().tobytes())
        if step == 1536:
            assert (
                path.hexdigest() == ref["stream"] and noise.hexdigest() == ref["signs"]
            )
        values, scale = bundle(net, data, sign)
        G = gradients(net, values)
        g = G[0] if edge is None else G[0] + G[edge]
        h = META["coefficient"] * G[1]
        stepvec = opt(g + h if arm.startswith("jac") else g)

        def sim(x, y):
            return (x @ y / (x.norm() * y.norm()).clamp_min(1e-30)).item()

        traces.append(
            [
                scale.item(),
                sim(g, h),
                sim(G[0], h),
                sim(G[2], G[3]),
                float(h.norm() / g.norm().clamp_min(1e-30)),
            ]
        )
        theta = t.nn.utils.parameters_to_vector(net.parameters()).detach()
        assign(net, theta + stepvec)
        if step in CUTS:
            t0 = t.tensor(traces)
            curves[step] = dict(
                n=len(t0),
                mean=t0.mean(0).tolist(),
                negative=(t0[:, 1:4] < 0).float().mean(0).tolist(),
            )
            traces.clear()
            metrics[step] = evaluate(net)
            metrics[step]["shadow"] = [r["localized"] for r in intervene(net)]
            print(
                seed,
                arm,
                step,
                *[
                    round(metrics[step][s], 4)
                    for s in ("joint", "far", "recall", "false")
                ],
                flush=True,
            )
    counts = []
    independent = [evaluate(net, key, counts) for key in META["confirm"]]
    blind = [evaluate(net, key) for key in META["blind"]]
    f = failures(net)
    check = inspect(net)
    check["extra"] = intervene(net, 7103)
    check["confirm"] = intervene(net, META["wick_confirm"])
    check["blind"] = intervene(net, META["wick_blind"])
    record(
        f"{arm}-{seed}",
        dict(
            seed=seed,
            arm=arm,
            steps=step,
            initial=initial,
            stream=path.hexdigest(),
            signs=noise.hexdigest(),
            final=fingerprint(net),
            metrics=metrics,
            curves=curves,
            audit=check,
            confirm=independent,
            counts=counts,
            blind=blind,
            flips=f,
            seconds=time.monotonic() - start,
        ),
    )


def price_gate(x, y):
    return dict(
        length=y["length"] >= 0.9,
        joint=y["joint"] >= max(0.5, x["joint"] - 0.02),
        far=y["far"] >= max(0.4, x["far"] - 0.02),
        turn=y["recall"] >= x["recall"] - 0.02,
        false=y["false"] <= x["false"] + 0.02,
    )


def avg(r):
    rows = r["confirm"]
    return {
        k: sum(m[k] for m in rows) / len(rows)
        for k in ("length", "joint", "far", "recall", "false", "mae_present")
    }


def gates(a, b):
    assert (
        all(a[k] == b[k] for k in ("seed", "initial", "stream", "signs", "steps"))
        and a["metrics"]["0"] == b["metrics"]["0"]
    )
    f = str(STEPS)
    check = price_gate(a["metrics"][f], b["metrics"][f])
    check.update({"fresh_" + k: z for k, z in price_gate(avg(a), avg(b)).items()})
    for name in ("shadow", "extra", "confirm"):
        check[name] = all(
            v["localized"] >= 0.5 and v["localized"] - u["localized"] >= 0.2
            for u, v in zip(a["audit"][name], b["audit"][name], strict=True)
        )
    check["order"] = all(
        v["pair_order"] >= 0.8 for v in b["audit"]["contrast"].values()
    )
    check["each_position"] = all(
        sum(
            b["audit"][name][side]["by_position"][j]
            for name in ("shadow", "extra", "confirm")
        )
        >= 1.5
        for side in (0, 1)
        for j in range(N)
    )
    return check


def evaluate_pair(a, b):
    u = gates(a, b)

    def fresh(x):
        return avg(dict(confirm=x["blind"]))

    u.update({"blind_" + k: v for k, v in price_gate(fresh(a), fresh(b)).items()})
    u["blind_shadow"] = all(
        v["localized"] >= 0.5 and v["localized"] - w1["localized"] >= 0.2
        for w1, v in zip(a["audit"]["blind"], b["audit"]["blind"], strict=True)
    )
    return u


def decide():
    results = {}
    for seed in SEEDS:
        r = {arm: json.loads((OUT / f"{arm}-{seed}.json").read_text()) for arm in ARMS}
        assert all(
            y["arm"] == arm and y["seed"] == seed and y["steps"] == STEPS
            for arm, y in r.items()
        )
        assert all(
            all(y[k] == r["price"][k] for k in ("initial", "stream", "signs"))
            and y["metrics"]["0"] == r["price"]["metrics"]["0"]
            for y in r.values()
        )
        results[seed] = {}
        for name in META["priority"]:
            refs = ["price", name.replace("jac_", "")]
            results[seed][name] = {a: evaluate_pair(r[a], r[name]) for a in refs}
    eligible = [
        name
        for name in META["priority"]
        if all(all(z.values()) for s in SEEDS for z in results[s][name].values())
    ]
    record(
        "decision",
        dict(
            checks=results, qualified=eligible, first=eligible[0] if eligible else None
        ),
    )
    for s, r in results.items():
        print(
            s,
            {
                k: {a: [x for x in v if not v[x]] for a, v in row.items()}
                for k, row in r.items()
            },
        )
    print("qualified", eligible)


if __name__ == "__main__":
    t.set_num_threads(1)
    if sys.argv[1] == "decision":
        decide()
    else:
        measure(int(sys.argv[1]), sys.argv[2])
