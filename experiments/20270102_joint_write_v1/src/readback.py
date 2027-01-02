"""Separate synthetic evaluation. Similarity is read from saved numbers only."""

from pathlib import Path
import hashlib
import sys
import numpy as np
import torch
from base import ensure, sha, read, save
from write import (
    init,
    SEEDS,
    ARMS,
    Writer,
    reload,
    fingerprint,
    quotes,
    legs,
    bars,
    price_input,
    recover,
    logit,
    price_cost,
    ANCHOR,
)


def rectangle(rng, n, stress=False, shift=False):
    a, e, s = legs(rng, n, stress)
    i, j = (1, 3) if shift else (0, 2)
    s = np.repeat(s, 4, axis=0)
    s[:, i] = np.tile([1, 1, -1, -1], n)
    s[:, j] = np.tile([1, -1, 1, -1], n)
    x = bars(a.repeat(4, 0), e.repeat(4, 0), s, stress)
    z = x.reshape(n, 4, 16, 4)
    ensure((np.sort(z, axis=2) == np.sort(z, axis=2)[:, :1]).all(), "same marginals")
    return x


def save_read(m, x):
    a = price_input(x)
    z = torch.cat([m(b) for b in a.split(128)]).contiguous()
    raw = z.numpy().astype("<f4").tobytes()
    restored = torch.tensor(np.frombuffer(raw, "<f4").copy().reshape(-1, 64))
    # Read rows in reverse in different batches. No original inputs in the decoder.
    err = {}
    for prec, r in [("fp32", restored), ("fp16", restored.half().float())]:
        h = torch.cat([m.decode(b) for b in r.flip(0).split(87)]).flip(0)
        v = recover(h)
        delta = np.abs(v - (x - ANCHOR))
        hits = (delta < 0.5).all(2)
        err[prec] = dict(
            worst=float(delta.max()), bars=int(hits.size), missed=int((~hits).sum())
        )
    ensure(err["fp32"]["missed"] == 0, "blind quote")
    return restored, dict(**err, record_hash=hashlib.sha256(raw).hexdigest())


def strip(m, z, test):
    a = z.reshape(-1, 4, 64)
    g = torch.tensor([1.0, -1.0, -1.0, 1.0])[None, :, None]
    delta = ((a * g).mean(1, keepdim=True) * g).reshape(-1, 64)
    base = z - delta

    def inverse(v):
        return torch.cat([m.decode(b) for b in v.split(128)]).flatten(1)

    diff = inverse(z) - inverse(base)
    return base, dict(
        input_identity_worst=float((diff - delta).abs().max()),
        energy_per_query=float(diff.square().sum(1).mean()),
        original_discrepancy=float(
            (inverse(z) - price_input(test).flatten(1)).abs().max()
        ),
    )


def geometry(x, candidates):
    n = len(x) // 4
    z = x.reshape(n, 4, -1).numpy().astype(float)
    c = candidates.reshape(n, 4, -1).numpy().astype(float)
    f = np.array([1, -1, -1, 1])
    u = (z * f[None, :, None]).mean(1)
    v = (c * f[None, :, None]).mean(1)

    # For each reference background compare the same two candidates on all four queries.
    def norm(x):
        return x / np.maximum(1e-12, np.linalg.norm(x, axis=2, keepdims=True))

    cos = norm(z) @ norm(c).transpose(0, 2, 1)
    m = (cos[:, :, 0] - cos[:, :, 1]) * f
    b = m > 1e-7
    mix = (u * v).sum(1)
    ratio = (u * u).sum(1) / (z * z).sum(2).mean(1)
    return dict(
        query_accuracy=float(b.mean()),
        all_four=float(b.all(1).mean()),
        consistent_mixed=float((mix > 1e-7).mean()),
        median_alignment=float(np.median(mix)),
        energy=float(ratio.mean()),
        win_fraction_for_same_candidate=float((cos[:, :, 0] > cos[:, :, 1]).mean()),
        mean_margin=float(m.mean()),
    )


def paired(d):
    n = len(d)
    rng = np.random.default_rng(510)
    sims = np.concatenate([d[rng.integers(n, size=(64, n))].mean(1) for _ in range(32)])
    return dict(
        gain=float(d.mean()),
        lo=float(np.quantile(sims, 0.025)),
        hi=float(np.quantile(sims, 0.975)),
    )


def measure_cost(m, samples):
    x, y, g = samples
    z, diag = save_read(m, x)
    v = price_cost(z, torch.tensor(y)).numpy()
    s = logit(z).numpy()
    p = np.clip(1 / (1 + np.exp(-np.clip(s, -32, 32))), 1 / 4096, 1 - 1 / 4096)
    e = (1 + 0.75**2 * g[::2] * g[1::2]) / 2
    reg = e * np.log2(e / p) + (1 - e) * np.log2((1 - e) / (1 - p))
    ensure(np.isfinite(v).all(), "finite")
    return dict(
        cost=float(v.mean()), oracle_regret_clipped=float(reg.mean()), **diag
    ), v


@torch.no_grad()
def evaluate(folder):
    rel = init()
    manifest = read(folder / "manifest.json")
    ensure(manifest["release"] == rel, "release")
    test = quotes(np.random.default_rng(7574), 8192)
    examples = {}
    for j, k in enumerate(("main", "shift", "stress")):
        rng = np.random.default_rng(10102 + j)
        examples[k] = [
            rectangle(rng, 1024, stress=k == "stress", shift=k == "shift")
            for _ in range(2)
        ]
    g = test[2]
    yy = test[1]
    truth = (1 + (0.75**2) * g[::2] * g[1::2] * yy[::2] * yy[1::2]) / 2
    oracle = float(-np.log2(truth).mean())
    trials = {}
    for seed in SEEDS:
        path = folder / f"{seed}.json"
        ensure(manifest["files"][path.name] == sha(path), "integrity")
        rec = read(path)
        ensure(rec["release"] == rel and rec["seed"] == seed, "identity")
        torch.manual_seed(seed)
        fresh = Writer("both")
        ensure(fingerprint(fresh) == rec["initial"], "init")
        models = {
            "raw": None,
            "zero": fresh,
            **{k: reload(k, rec["final"][k]) for k in ARMS},
        }
        scores = {}
        costs = {}
        for arm, net in models.items():
            if net is None:
                x, y, g = test
                v = price_cost(price_input(x).flatten(1), torch.tensor(y)).numpy()
                base = dict(cost=float(v.mean()))
            else:
                base, v = measure_cost(net, test)
            costs[arm] = v
            for k, frames in examples.items():
                if net is None:
                    z = [price_input(x).flatten(1) for x in frames]
                    err = []
                else:
                    items = [save_read(net, x) for x in frames]
                    z, err = zip(*items)
                base[k] = dict(**geometry(*z), audit=err)
                if net is not None and k == "main":
                    collapsed, shift = strip(net, z[0], frames[0])
                    base["mixed_removal"] = dict(**geometry(collapsed, z[1]), **shift)
            scores[arm] = base
        diffs = {k: paired(v - costs["both"]) for k, v in costs.items() if k != "both"}
        key = scores["both"]
        b = key["main"]
        checks = dict(
            cost=key["cost"] < 0.95
            and all(diffs[k]["lo"] > 0 for k in ("raw", "zero", "unlinked", "sum")),
            direct=key["mixed_removal"]["all_four"] < 0.01
            and b["all_four"] >= 0.75
            and b["consistent_mixed"] >= 0.95,
            source=max(
                scores[k]["main"]["all_four"]
                for k in ("raw", "sum", "zero", "unlinked")
            )
            < 0.25,
        )
        extra = dict(
            over_content=diffs["content"]["lo"] > 0
            and b["all_four"] > scores["content"]["main"]["all_four"],
            over_product=diffs["product"]["lo"] > 0
            and b["all_four"] > scores["product"]["main"]["all_four"],
            stress=key["stress"]["all_four"] >= 0.75,
            shift=key["shift"]["all_four"] >= 0.75,
        )
        print(seed, checks, extra, flush=True)
        trials[str(seed)] = dict(
            scores=scores,
            paired=diffs,
            checks=checks,
            extra=extra,
            passed=all(checks.values()),
            curve=rec["curve"],
            exposure=rec["exposure"],
            parameters=rec["parameters"],
        )
    return dict(
        release=rel,
        manifest=sha(folder / "manifest.json"),
        known_rule=oracle,
        trials=trials,
        primary=all(v["passed"] for v in trials.values()),
    )


if __name__ == "__main__":
    save(Path(sys.argv[2]), evaluate(Path(sys.argv[1])))
