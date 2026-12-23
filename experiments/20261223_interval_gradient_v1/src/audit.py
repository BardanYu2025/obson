"""Synthetic CPU mechanism screen. Two matched arms and predeclared gates."""

import hashlib
import json
import sys
import time
import torch
from .series import N, batch, targets
from .metrics import baselines, evaluate
from .net import State
from .identity import verify, emit, read, CFG, ROOT


def start(seed):
    torch.manual_seed(seed)
    return State()


def fingerprint(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def weights():
    x = torch.cat([batch(680, k) for k in range(1, 65)])
    stack = targets(x, CFG["spans"])
    parts = stack.split([2 * (2 * N // span - 1) for span in CFG["spans"]], 1)
    scalars = []
    for p in parts:
        rms = p.reshape(-1, 2).square().mean(0).sqrt()
        assert min(rms) > 0
        scalars.append(rms.repeat(p.shape[1] // 2) * p.shape[1] ** 0.5)
    return torch.cat(scalars)


def losses(model, x, scale, send):
    p, r = model(x, send)
    a = (p - x).abs().flatten(1)[:, 1:].mean()
    b = ((r - targets(x, CFG["spans"])) / scale).square().sum(1).mean() / len(
        CFG["spans"]
    )
    return a, b


def grads(net, a, b):
    def vector(loss):
        return torch.cat(
            [
                p.flatten()
                for p in torch.autograd.grad(loss, net.encoder(), retain_graph=True)
            ]
        )

    g, h = vector(a), vector(b)
    p, q = g.norm().item(), h.norm().item()
    assert p > 0 and q > 0
    return dict(price=p, aux=q, cos=float(g @ h) / (p * q))


def calibrate():
    scale = weights()
    evidence = []
    for seed in CFG["seeds"]:
        model = start(seed)
        for i in range(1, 1 + CFG["batches_for_grad"]):
            a, b = losses(model, batch(701, i), scale, True)
            evidence.append(grads(model, a, b))
    # Weight fixed across seeds and arms. Conservative per-batch projection guard.
    ratios = torch.tensor(
        [v["price"] / v["aux"] for v in evidence], dtype=torch.float64
    )
    lam = min(CFG["ratio"] * ratios.quantile(0.5).item(), 0.5 * ratios.min().item())
    return dict(records=evidence, weight=lam, scale=scale.tolist())


def optimizers(net):
    ordinary, wide = [], []
    for name, p in net.named_parameters():
        if name.startswith("questions."):
            continue
        (wide if name.startswith("u.") else ordinary).append(p)
    opts = [
        torch.optim.AdamW(
            [
                dict(params=ordinary, lr=CFG["main_lr"]),
                dict(params=wide, lr=CFG["wide_lr"]),
            ],
            weight_decay=CFG["decay"],
        ),
        torch.optim.AdamW(
            net.questions.parameters(), lr=CFG["wide_lr"], weight_decay=CFG["decay"]
        ),
    ]
    return opts


def train(seed, arm):
    rev = verify()
    t = time.monotonic()
    assert (
        seed in CFG["seeds"]
        and arm in CFG["arms"]
        and CFG["no_real_data"]
        and not CFG["cuda"]
    )
    init = calibrate()
    lam = init["weight"]
    scale = torch.tensor(init["scale"])
    model = start(seed)
    entry = fingerprint(model)
    opt = optimizers(model)
    stream = hashlib.sha256()
    history = {}
    total = torch.zeros(2)
    last = 0
    for k in range(CFG["steps"] + 1):
        if k:
            x = batch(seed, k)
            stream.update(x.numpy().tobytes())
            for o in opt:
                o.zero_grad(set_to_none=True)
            a, b = losses(model, x, scale, arm == "send")
            total += torch.stack([a.detach(), b.detach()])
            (a + lam * b).backward()
            for o in opt:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in o.param_groups for p in g["params"]],
                    1.0,
                    error_if_nonfinite=True,
                )
                o.step()
        if k in CFG["milestones"]:
            # Fixed monitor data, no optimization or tuning on these inputs.
            qa, qb = losses(model, batch(702, 1), scale, True)
            rec = grads(model, qa, qb)
            rec["hypothetical_ratio"] = lam * rec["aux"] / rec["price"]
            rec["applied_ratio"] = rec["hypothetical_ratio"] if arm == "send" else 0.0
            obs = evaluate(model)
            history[str(k)] = dict(
                metrics=obs,
                monitor=rec,
                block_loss=None if not k else (total / (k - last)).tolist(),
            )
            print(
                seed,
                arm,
                k,
                "price",
                obs["price"]["mae"],
                "new",
                obs["transfer"]["nmse"],
                "order",
                obs["transfer"]["order"],
                round(time.monotonic() - t, 1),
                flush=True,
            )
            last = k
            total.zero_()
    report = dict(
        commit=rev,
        seed=seed,
        arm=arm,
        start=entry,
        end=fingerprint(model),
        exposure=stream.hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
        calibration=init,
        history=history,
        updates=k,
        elapsed=time.monotonic() - t,
        torch_version=str(torch.__version__),
        device="cpu",
    )
    emit(f"{arm}-{seed}.json", report)


def gates(a, b, baseline):
    # a = stop, b = send. All metrics fixed at last update.
    g = {}
    for field in ("mae", "far", "near", "p95"):
        g[field] = b["price"][field] <= CFG["max_cost_ratio"] * a["price"][field]
    for field, s in [
        ("recall", -1),
        ("false_turn", 1),
        ("tie_break", 1),
        ("strict_tie_break", 1),
    ]:
        g[field] = s * (b["price"][field] - a["price"][field]) <= CFG["max_rate_cost"]
    for side in ("upper", "lower"):
        for field in ("response_error", "outside_peak"):
            g[side + "_" + field] = (
                b["wicks"][side][field]
                <= CFG["max_cost_ratio"] * a["wicks"][side][field]
            )
    for side in ("high", "low"):
        v = b["corners"][side]
        g[side + "_relevant"] = max(v["mae"], v["mixed_error"]) <= CFG["response_error"]
        g[side + "_irrelevant"] = v["nuisance"] <= CFG["nuisance_error"]
    for i, n in enumerate(CFG["unseen"]):
        cost = b["transfer"]["nmse"][i]
        g[str(n)] = cost <= (1 - CFG["min_gain"]) * a["transfer"]["nmse"][i]
        g[str(n) + "_controls"] = cost < min(v["nmse"][i] for v in baseline.values())
    g["order"] = b["transfer"]["order"] >= a["transfer"]["order"] + CFG["order_gain"]
    g["order_controls"] = b["transfer"]["order"] > max(
        v["order"] for v in baseline.values()
    )
    g["taught"] = b["taught_nmse"] <= 1 - CFG["min_trained_skill"]
    return g


def decide():
    rev = verify()
    baseline = baselines()
    gate = {}
    for seed in CFG["seeds"]:
        pair = [
            read(ROOT / "reports/20261223_cpu" / f"{arm}-{seed}.json")
            for arm in CFG["arms"]
        ]
        for arm, r in zip(CFG["arms"], pair):
            assert (r["commit"], r["seed"], r["arm"], r["updates"]) == (
                rev,
                seed,
                arm,
                CFG["steps"],
            )
        assert all(
            pair[0][k] == pair[1][k]
            for k in ["start", "exposure", "calibration", "parameters"]
        )
        assert pair[0]["history"]["0"]["metrics"] == pair[1]["history"]["0"]["metrics"]
        assert pair[0]["end"] != pair[1]["end"]
        assert all(p["calibration"] == pair[0]["calibration"] for p in pair)
        if seed == CFG["seeds"][0]:
            fixed = pair[0]["calibration"]
        assert fixed == pair[0]["calibration"]
        a, b = [p["history"][str(CFG["steps"])]["metrics"] for p in pair]
        gate[str(seed)] = gates(a, b, baseline)
    output = dict(
        commit=rev,
        checks=gate,
        controls=baseline,
        eligible=all(all(v.values()) for v in gate.values()),
        launch=False,
        promotion=False,
        real_weight_updates=0,
        synthetic_updates=CFG["steps"] * len(gate) * 2,
        gpu=False,
        market_network=False,
    )
    print(json.dumps(output, allow_nan=False))
    emit("decision.json", output)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:] == ["decide"]:
        decide()
    else:
        train(int(sys.argv[1]), sys.argv[2])
