"""Readout calibration is disjoint from adversarial synthetic twins."""

import numpy as np
import torch
import torch.nn.functional as F
from .signals import make, pack, crop, normalize


def linear(x, y):
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    a = x - mx
    w = torch.linalg.solve(
        a.T @ a + 0.001 * len(a) * torch.eye(a.size(1), dtype=a.dtype), a.T @ (y - my)
    )
    return lambda z: ((z.double() - mx) @ w + my).float()


def diversity(x):
    u = x.double() - x.double().mean(0)
    s = torch.linalg.eigvalsh(u.T @ u).clamp_min(0)
    p = s / s.sum().clamp_min(1e-20)
    return dict(
        sd=float(x.std(0, unbiased=False).mean()),
        rank=float((-(p * p.clamp_min(1e-20).log()).sum()).exp()),
    )


def hit(a):
    return (1 + a.sign()) * 0.5


def choice(pred, truth):
    # paired choices, one observation at a time; no paired predictions used here
    d = ((pred - truth.flip(1)).square() - (pred - truth).square()).mean(-1)
    return hit(d).mean(1)


def location(net, start, x, q):
    # Eight equally spaced candidate addresses in the common history, step 56.
    bank = []
    for j in range(8):
        t = 1 + (start - 1 + 56 * j) % 448
        bank.append(net.enc(normalize(crop(x, t))[0]))
    b = torch.stack(bank, 1)
    scores = F.cosine_similarity(b, q[:, None], dim=2)
    return (
        (
            (scores[:, 0] == scores.amax(1))
            / (scores == scores.amax(1, keepdim=True)).sum(1)
        )
        .mean()
        .item()
    )


def probe(net, cfg):
    x, start = make(cfg["calibration_stream"], 0, cfg["probe_n"])
    p, s, i, _ = pack(x, start)
    whole = net.enc(p[: len(x)])
    direct = net.enc(s)
    qr = net.query(whole, i[: len(x)])[0]
    y = s[:, :, 3]
    return (
        linear(direct, y),
        linear(qr, y),
        {
            k: diversity(v)
            for k, v in dict(whole=whole, direct=direct, query=qr).items()
        },
    )


def retrieval(a):
    # [pairs,member,marker,192]; query original, compare changed marker with changed structure.
    return hit(
        F.cosine_similarity(a[:, :, 0], a[:, :, 1], dim=-1)
        - F.cosine_similarity(a[:, :, 0], a.flip(1)[:, :, 0], dim=-1)
    ).mean(1)


def reduce_scores(rows, offset):
    values = torch.stack(tuple(rows.values()), 1).double().numpy()
    assert np.isfinite(values).all()
    means = dict(zip(rows, values.mean(0).tolist(), strict=True))
    bands = {}
    for k, mask in zip(
        ("far", "middle", "near"),
        [offset < 150, (offset >= 150) & (offset < 299), offset >= 299],
        strict=True,
    ):
        assert mask.any()
        bands[k] = dict(
            count=int(mask.sum()),
            **{
                m: float(rows[m][mask].mean())
                for m in ("direct", "query", "shift", "wrong")
            },
        )
    return dict(mean=means, age=bands)


@torch.no_grad()
def evaluate(net, cfg):
    net.eval()
    direct_probe, own_probe, stats = probe(net, cfg)
    result = dict(diversity=stats, questions={})
    for j, question in enumerate(cfg["questions"]):
        x, start, _ = make(cfg["evaluation_stream"], j, cfg["pairs"], question)
        b = len(start)
        full = x.flatten(0, 2)
        a = start.repeat_interleave(4)
        p, s, i, positions = pack(full, a)
        z = net.enc(p)
        q, pos = net.query(z, i)
        true = s[:, :, 3].reshape(b, 2, 2, 64)
        direct = net.enc(s).reshape(b, 2, 2, -1)
        first, second = [v.reshape(b, 2, 2, -1) for v in q.chunk(2)]
        # use different input pair for the address query, with the same target coordinates
        wrong = net.query(z[: len(full)], 1 + (a - 1 + 224) % 448)[0].reshape(
            b, 2, 2, -1
        )
        other = z[: len(full)].reshape(b, 2, 2, -1).roll(1, 0)
        flip = torch.from_numpy(
            np.random.default_rng([391, j]).integers(0, 2, size=b).astype(bool)
        )
        other[flip] = other[flip].flip(1)
        mixed = net.query(other.flatten(0, 2), a)[0].reshape(b, 2, 2, -1)
        blank = net.query(torch.zeros_like(z[: len(full)]), a)[0].reshape(b, 2, 2, -1)
        y = true[:, :, 0]
        pred = direct_probe(first[:, :, 0])
        rows = {
            "direct": choice(direct_probe(direct[:, :, 0]), y),
            "query": choice(pred, y),
            "shift": choice(direct_probe(second[:, :, 0]), y),
            "own": choice(own_probe(first[:, :, 0]), y),
            "marker": choice(direct_probe(first[:, :, 1]), true[:, :, 1]),
            "marker_shift": choice(direct_probe(second[:, :, 1]), true[:, :, 1]),
            "wrong": choice(direct_probe(wrong[:, :, 0]), y),
            "shuffled": choice(direct_probe(mixed[:, :, 0]), y),
            "blank": choice(direct_probe(blank[:, :, 0]), y),
            "pair_assignment": hit(
                ((pred[:, 0] - pred[:, 1]) * (y[:, 0] - y[:, 1])).sum(1)
            ),
            "direct_cos": retrieval(direct),
            "query_cos": retrieval(first),
            "whole_cos": retrieval(z[: len(full)].reshape(b, 2, 2, -1)),
        }
        rows["window_average"] = (rows["query"] + rows["shift"]) / 2
        rows["marker_average"] = (rows["marker"] + rows["marker_shift"]) / 2
        rec = reduce_scores(rows, start)
        rec["pair_scores"] = {k: r.tolist() for k, r in rows.items()}
        # Location and distances use the original marker and original parent only.
        loc = location(net, a[::2], full[::2], first[:, :, 0].flatten(0, 1))
        rec.update(
            top1=loc,
            position_mae=float((pos - positions).abs().mean()),
            aligned_cos=float(
                F.cosine_similarity(first[:, :, 0], direct[:, :, 0], dim=-1).mean()
            ),
            wrong_cos=float(
                F.cosine_similarity(wrong[:, :, 0], direct[:, :, 0], dim=-1).mean()
            ),
            overlap_cos=float(
                F.cosine_similarity(first[:, :, 0], second[:, :, 0], dim=-1).mean()
            ),
            direct_close_mae=float((direct_probe(direct[:, :, 0]) - y).abs().mean()),
            read_close_mae=float((pred - y).abs().mean()),
            signed_gain=float(
                ((pred[:, 0] - pred[:, 1]) * (y[:, 0] - y[:, 1])).sum()
                / (y[:, 0] - y[:, 1]).square().sum()
            ),
        )
        result["questions"][question] = rec
    return result


def summarize_gradients(rows, cfg):
    keys = list(rows[0]["before"])
    co = np.array([r["cos"] for r in rows])
    norms = np.array([r["norm"] for r in rows])
    out = {
        "names": keys,
        "n": len(rows),
        "norm_median": np.median(norms, 0).tolist(),
        "combined_ratio_median": float(np.median([r["aggregate_ratio"] for r in rows])),
        "max_gradient_error": max(r["gradient_residual"] for r in rows),
        "loss_rise": sum(r["total_after"] > r["total"] for r in rows),
        "pairs": {},
        "harm": {},
    }
    for i, k in enumerate(keys):
        for j in range(i):
            active = (norms[:, i] > 1e-9) & (norms[:, j] > 1e-9)
            a = co[active, i, j]
            out["pairs"][keys[j] + "-" + k] = dict(
                n=int(len(a)),
                negative=int((a < 0).sum()),
                median=float(np.median(a)) if len(a) else None,
            )
        flag = sum(
            r["after"][k] > r["before"][k] and r["dot_update"][i] > 0 for r in rows
        )
        out["harm"][k] = dict(
            count=flag, warning=flag / len(rows) >= cfg["gates"]["frequent_harm"]
        )
    out["strong_cancellation"] = (
        out["combined_ratio_median"] < cfg["gates"]["clip_ratio"]
    )
    return out


def ci(a, b):
    v = np.subtract(a, b)
    i = np.random.default_rng(721).integers(len(v), size=(2000, len(v)))
    return dict(
        gain=float(v.mean()), pair95=np.quantile(v[i].mean(1), [0.025, 0.975]).tolist()
    )


def decision(results, cfg):
    g = cfg["gates"]
    seeds = {}
    for seed in cfg["seeds"]:
        group = results[str(seed)]
        f = group["joint"]["metrics"]
        rank = all(
            v["rank"] >= g["rank"] and v["sd"] >= g["scatter"]
            for v in f["diversity"].values()
        )
        topics = {}
        for name, t in f["questions"].items():
            a = t["mean"]

            def scores(arm):
                return group[arm]["metrics"]["questions"][name]["pair_scores"][
                    "window_average"
                ]

            def check(u, v):
                return ci(scores(u), scores(v))

            diffs = {
                u + "-" + v: check(u, v)
                for u, v in [
                    ("joint", "initial"),
                    ("joint", "replay"),
                    ("move", "align"),
                    ("joint", "move"),
                    ("replay", "align"),
                ]
            }
            topics[name] = dict(
                local=a["direct"] >= g["direct"],
                read=min(a["query"], a["shift"]) >= g["query"],
                address=a["window_average"] - max(a["wrong"], a["shuffled"])
                >= g["control_gap"],
                nuisance=a["window_average"] - a["marker_average"] <= g["wick_drop"],
                location=t["top1"] >= g["location"],
                improvement=diffs["joint-initial"]["gain"] >= g["initial_gain"]
                and diffs["joint-replay"]["gain"] >= g["baseline_gain"],
                cosine=a["query_cos"] > 0.60,
                whole_cosine=a["whole_cos"] > 0.60,
                delta=diffs,
            )
        content = rank and all(
            all(t[k] for k in ["local", "read", "address", "nuisance", "location"])
            for t in topics.values()
        )
        seeds[str(seed)] = dict(
            rank=rank,
            content=content,
            increment=sum(t["improvement"] for t in topics.values()) >= 2,
            questions=topics,
        )
    return dict(
        seeds=seeds,
        content_both=all(v["content"] for v in seeds.values()),
        increment_both=all(v["increment"] for v in seeds.values()),
        query_cosine_both=all(
            t["cosine"] for v in seeds.values() for t in v["questions"].values()
        ),
        whole_cosine_both=all(
            t["whole_cosine"] for v in seeds.values() for t in v["questions"].values()
        ),
    )
