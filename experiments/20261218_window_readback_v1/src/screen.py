"""Paired artificial validation. No neural operation on market quotes."""

import hashlib
import json
import time
import copy
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .geometry import Net, objective
from .paths import order, batch, binding

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/design.json").read_text())
KINDS = ("time_off", "kernel_off", "time", "kernel")


def rng(n):
    return torch.Generator().manual_seed(n)


def fingerprint(m):
    h = hashlib.sha256()
    for a in m.state_dict().values():
        h.update(a.detach().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def features(model, x, kind):
    return torch.cat(
        [
            model(xi, torch.ones(xi.shape[:2], dtype=torch.bool), kind)
            for xi in x.split(8)
        ]
    ).double()


def retrieval(x, y):
    x, y = F.normalize(x), F.normalize(y)
    a, b = x.chunk(2)
    c, d = y.chunk(2)
    gap = torch.stack(
        [
            (a * (c - d)).sum(1),
            (b * (d - c)).sum(1),
            (c * (a - b)).sum(1),
            (d * (b - a)).sum(1),
        ]
    )
    return (0.5 + 0.5 * gap.sign()).mean(0)


def probe(emb):
    x = emb.double().reshape(-1, 4, emb.shape[-1])
    a, b = x.chunk(2)
    avg = a.mean((0, 1))
    sd = a.std((0, 1)).clamp_min(1e-6)
    fit = ((a - avg) / sd).flatten(0, 1)
    truth = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
    w = torch.linalg.solve(
        fit.T @ fit / len(fit) + 0.003 * torch.eye(a.shape[-1]),
        fit.T @ truth.repeat(len(a)) / len(fit),
    )
    z = ((b - avg) / sd) @ w
    hit = (z * truth).sign() * 0.5 + 0.5
    pair = (z[:, [0, 3]] - z[:, [1, 2]]).sign() * 0.5 + 0.5
    return hit.mean(1), pair.mean(1), (pair == 1).all(1).double()


def turns(c):
    d = c.diff(dim=1)
    return torch.where(d[:, :-1] * d[:, 1:] < 0, d[:, :-1].sign(), 0.0)


@torch.no_grad()
def transfer(m, kind, n):
    # New unlabelled paths in each partition. Equal endpoints. The held question
    # is whether the earliest strictly larger high was in the earlier half.
    from .paths import candles

    g = rng(90218)
    walk = torch.randn(768, n, generator=g).cumsum(1)
    bridge = walk - walk[:, -1:] * (torch.arange(1, n + 1) / n)
    x = candles(0.45 * bridge, 0.5, g)
    z = features(m, x, kind)[:, -1]
    actual = (x[:, : n // 2, 1].amax(1) - x[:, n // 2 :, 1].amax(1)).double().sign()
    assert (actual != 0).all()

    # Same calibration access, 16 numbers of time-ordered closing averages.
    def decode(code):
        a, b = code[:384], code[384:]
        avg = a.mean(0)
        sd = a.std(0).clamp_min(1e-7)
        f = (a - avg) / sd
        y = actual[: len(a)]
        w = torch.linalg.solve(
            f.T @ f / len(a) + 0.003 * torch.eye(f.shape[-1]),
            f.T @ (y - y.mean()) / len(a),
        )
        score = ((b - avg) / sd) @ w + y.mean()
        return 0.5 + 0.5 * actual[384:] * score.sign()

    fixed = x[:, :, 3].reshape(len(x), 16, -1).double().mean(2)
    # quote recovery via the summary alone without calibration or input
    pred = m.path(z.float()).reshape(x.shape).double()
    target = x.double() - x.double().mean(1, keepdim=True)
    target = target / target.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-5)
    err = (pred - target).square().mean((1, 2))
    return dict(
        transfer=decode(z), control=decode(fixed), mse=err, transfer_truth=actual[384:]
    )


@torch.no_grad()
def eval_one(m, kind, n, count):
    a, b = order(n, count, rng(43011 + n))
    # storage, not a transient trunk state
    ua, ub = [features(m, q, kind)[:, -1] for q in (a, b)]
    delta = torch.stack([ua[count:] - ua[:count], ub[count:] - ub[:count]])
    vals = dict(
        order=retrieval(ua, ub),
        change=delta.norm(dim=-1).mean(0),
        **{
            "last_only": retrieval(
                a[:, -n // 4 :].flatten(1), b[:, -n // 4 :].flatten(1)
            )
        },
        raw_order=retrieval(a.flatten(1), b.flatten(1)),
    )
    q = binding(n, count * 2, rng(47511 + n))
    enc = features(m, q, kind)
    for name, emb in [("last", enc[:, -2]), ("window", enc[:, -1])]:
        vals[name], vals[name + "_pair"], vals[name + "_both"] = probe(emb)
    del enc
    q = batch(n, count, rng(49233 + n), True)[0].double()
    s = torch.cat([q[:, :-1], q[:, 1:]])
    x = s - s[:, :1, :1]
    z = features(m, s.float(), kind)[:, :-1]
    y = m.price(z.float()).double()
    residual = (x - y).float().double()
    r = y + residual
    score = dict(
        mae=(x - y).abs().mean((1, 2)),
        base=(x.abs()).mean((1, 2)),
        residual_max=(x - r).abs().flatten(1).amax(1),
    )
    target = turns(q[:, :, 3])[:, 1:-1]
    for tag, v in [("learn", y), ("corrected", r)]:
        a, b = turns(v[:, :, 3]).chunk(2)
        a, b = a[:, 1:], b[:, :-1]
        mask = target != 0
        score[tag + "_recall"] = ((a == target) & (b == target) & mask).sum(
            1
        ) / mask.sum(1).clamp_min(1)
        score[tag + "_false"] = (
            ((a != 0).float() + (b != 0).float()) * 0.5 * (~mask)
        ).sum(1) / (~mask).sum(1).clamp_min(1)
    # A cheaper arithmetic control, explicit FP16 OHLC storage
    half = x.half().double()
    score["raw_half_mae"] = (x - half).abs().mean((1, 2))
    # Separate true flats: a tiny sign error must not manufacture a turning point.
    flat = q.clone()
    flat[:, 2::4] = flat[:, 1:-1:4]
    flat = flat[:, 1:]
    truth = turns(flat[:, :, 3])
    trueflat = flat[:, :, 3].diff(dim=1) == 0
    selected = trueflat[:, 1:] | trueflat[:, :-1]
    assert torch.all(truth[selected] == 0)
    zh = features(m, flat.float(), kind)[:, :-1]
    predicted = m.price(zh.float())[:, :, 3]
    score["flat_false"] = ((turns(predicted) != 0) & selected).sum(1) / selected.sum(1)
    # Independent bit for exact equality only. Never used for unprotected metrics.
    flatdir = predicted.diff(dim=1)
    flagdir = torch.where(trueflat, 0, flatdir)
    alarm = flagdir[:, :-1] * flagdir[:, 1:] < 0
    score["bit_flat_false"] = (alarm & selected).sum(1) / selected.sum(1)
    vals.update(transfer(m, kind, n))
    agg = {k: float(v.mean()) for k, v in {**vals, **score}.items()}
    agg["residual_max"] = float(score["residual_max"].max())
    return agg, {k: v.numpy() for k, v in {**vals, **score}.items()}


def intervals(a, b):
    r = np.random.default_rng(7291)
    gaps = {}
    for k in (
        "transfer",
        "mse",
        "order",
        "last_pair",
        "last_both",
        "window_pair",
        "learn_recall",
        "learn_false",
        "flat_false",
    ):
        d = a[k] - b[k]
        j = r.integers(0, len(d), size=(5000, len(d)))
        gaps[k] = [float(d.mean()), *np.quantile(d[j].mean(1), [0.005, 0.995]).tolist()]
    return gaps


def main(out):
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for seed in CFG["seeds"]:
        torch.manual_seed(seed)
        base = Net()
        model = {k: copy.deepcopy(base) for k in KINDS}
        opt = {
            k: torch.optim.AdamW(
                v.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
            )
            for k, v in model.items()
        }
        assert len(set([fingerprint(v) for v in model.values()])) == 1
        g = rng(seed + 1010)
        trace = []
        stream = hashlib.sha256()
        meta = {
            "seed": seed,
            "initial": fingerprint(base),
            "parameters": sum(p.numel() for p in base.parameters()),
        }
        start = time.monotonic()
        for i in range(1, CFG["steps"] + 1):
            q, mask = batch(512, 4, g)
            stream.update(q.numpy().tobytes() + mask.numpy().tobytes())
            for kind, m in model.items():
                o = opt[kind]
                o.zero_grad(set_to_none=True)
                terms = objective(m, kind, q, mask)
                w = terms.new_tensor(CFG["weights"])
                if i in (1, 20, CFG["steps"]):
                    grad = [
                        float(
                            torch.autograd.grad(v, m.input.weight, retain_graph=True)[
                                0
                            ].norm()
                        )
                        for v in terms
                    ]
                    if not (
                        min(grad[:4]) > 0 and ((grad[4] == 0) == kind.endswith("_off"))
                    ):
                        raise ArithmeticError(grad)
                    meta[f"grad_{kind}_{i}"] = grad
                (terms @ w).backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    [
                        v
                        for name, v in m.named_parameters()
                        if not name.startswith("path.")
                    ],
                    1.0,
                    error_if_nonfinite=True,
                )
                torch.nn.utils.clip_grad_norm_(
                    m.path.parameters(), 1.0, error_if_nonfinite=True
                )
                o.step()
                trace.append([i, *terms.detach().tolist(), float(norm)])
            if i == 1 or i % 40 == 0:
                print(
                    "synthetic", seed, i, round(time.monotonic() - start, 1), flush=True
                )
        meta["training_sha256"] = stream.hexdigest()
        meta["last"] = {k: fingerprint(m) for k, m in model.items()}
        np.save(out / f"{seed}-loss.npy", np.array(trace))
        # only synthetic weights, never fed any market observations.
        torch.save(
            {k: v.state_dict() for k, v in model.items()}, out / f"{seed}-artificial.pt"
        )
        meta["panels"] = {}
        for n, count in [(512, 128)]:
            scores = {}
            raw = {}
            for k, m in model.items():
                for status, net in [("start", base), ("end", m)]:
                    label = k + "_" + status
                    scores[label], raw[label] = eval_one(net, k, n, count)
                    print(
                        "probe",
                        seed,
                        n,
                        label,
                        [
                            round(scores[label][j], 4)
                            for j in [
                                "order",
                                "last_pair",
                                "last_both",
                                "window_pair",
                                "learn_recall",
                                "learn_false",
                                "flat_false",
                            ]
                        ],
                        flush=True,
                    )
            np.savez_compressed(
                out / f"{seed}-n{n}.npz",
                **{f"{a}_{k}": v for a, z in raw.items() for k, v in z.items()},
            )
            dif = {
                k: intervals(raw["kernel_end"], raw[k])
                for k in ["kernel_start", "kernel_off_end", "time_end", "time_off_end"]
            }
            # Additional same-truth paired differences for T and direct fixed means.
            dif["time_delta"] = intervals(raw["time_end"], raw["time_off_end"])
            dif["interaction"] = intervals(
                {k: v - raw["kernel_off_end"][k] for k, v in raw["kernel_end"].items()},
                {k: v - raw["time_off_end"][k] for k, v in raw["time_end"].items()},
            )
            anchor = dict(raw["kernel_end"])
            anchor["transfer"] = anchor["control"]
            dif["fixed_transfer"] = intervals(raw["kernel_end"], anchor)["transfer"]
            meta["panels"][str(n)] = dict(scores=scores, contrasts=dif)
        (out / f"{seed}.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
