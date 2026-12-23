"""Matched artificial experiment only. No external data, no real weights."""

import torch as t
import time, json, sys
from hashlib import sha256
from .balance import Step, guard, gradients, objectives, audit, assign, META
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
)
from .probe import inspect, intervene


def measure(seed, arm):
    start = time.monotonic()
    assert arm in ARMS and seed in SEEDS and STEPS == META["steps"]
    rng, aux = maker(seed + 1000), maker(seed + 7100)
    net = build(seed)
    initial = fingerprint(net)
    ref = META[str(seed)]
    assert initial == ref["initial"]
    k = sum(p.numel() for p in net[0].parameters())
    size = sum(p.numel() for p in net.parameters())
    primary, mixed = Step(size, STEPS), Step(size, STEPS)
    path, noise = sha256(), sha256()
    metrics = {0: evaluate(net)}
    curves = {}
    index = 4 if arm.startswith("wick") else 3
    protected = arm.endswith("_guard")
    traces = []
    audit_rows = []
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
        values = objectives(net, data, sign)
        G = gradients(net, values)
        g = G[0]
        h = META["coefficient"] * G[index]
        a, b = primary(g), mixed(g + h)
        c, hit = guard(a, b, G[:3])
        actual = a if arm == "price" else (c if protected else b)

        def cosine(x, y):
            return (x @ y / (x.norm() * y.norm()).clamp_min(1e-30)).item()

        traces.append(
            [
                cosine(g, h),
                cosine(g[:k], h[:k]),
                cosine(g[k:], h[k:]),
                float(h.norm() / g.norm().clamp_min(1e-30)),
                float(hit),
                *((G[:3] @ (b - a)) > 0).float().tolist(),
                *((G[:3] @ (actual - a)) > 1e-7).float().tolist(),
                float((b - c).norm() / (b - a).norm().clamp_min(1e-30)),
            ]
        )
        origin = t.nn.utils.parameters_to_vector(net.parameters()).detach()
        if step == 1 or step % 64 == 0:
            # The same state, the same batch, independent new batch, no side effects.
            fresh = draw(B + M, maker(800000 + step))
            audit_rows.append(
                t.stack([audit(net, d, origin, [a, b, c]) for d in (data, fresh)])
            )
        assign(net, origin + actual)
        if step in CUTS:
            stats = t.tensor(traces)
            replay = t.stack(audit_rows)
            stats1 = replay[:, :, 1:] - replay[:, :, :1]
            curves[step] = dict(
                count=len(traces),
                cosines=stats[:, :3].mean(0).tolist(),
                negative=(stats[:, :3] < 0).float().mean(0).tolist(),
                median_ratio=stats[:, 3].median().item(),
                projected=stats[:, 4].mean().item(),
                raw_harm=stats[:, 5:8].mean(0).tolist(),
                chosen_harm=stats[:, 8:11].mean(0).tolist(),
                avg_fraction_removed=stats[:, 11].mean().item(),
                replays=len(audit_rows),
                delta_vs_primary=stats1.mean(0).tolist(),
                worse=(stats1 > 0).float().mean(0).tolist(),
            )
            traces.clear()
            audit_rows.clear()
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
                metrics[step]["shadow"],
                flush=True,
            )
    counts = []
    independent = [evaluate(net, key, counts) for key in META["confirm"]]
    check = inspect(net)
    check["extra"] = intervene(net, 7103)
    check["confirm"] = intervene(net, META["wick_confirm"])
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


def decide():
    results = {}
    for seed in SEEDS:
        runs = {
            arm: json.loads((OUT / f"{arm}-{seed}.json").read_text()) for arm in ARMS
        }
        assert all(
            r["arm"] == arm and r["seed"] == seed and r["steps"] == STEPS
            for arm, r in runs.items()
        )
        results[seed] = {arm: gates(runs["price"], runs[arm]) for arm in ARMS[1:]}
    candidates = [
        arm
        for arm in META["priority"]
        if all(all(results[s][arm].values()) for s in SEEDS)
    ]
    record(
        "decision",
        dict(
            checks=results,
            qualified=candidates,
            first=candidates[0] if candidates else None,
        ),
    )
    print(results, candidates)


if __name__ == "__main__":
    t.set_num_threads(1)
    if sys.argv[1] == "decision":
        decide()
    else:
        measure(int(sys.argv[1]), sys.argv[2])
