"""Training-only calibration. One proposal, one paired check, one locked vector."""

import numpy as np
import torch
from .identity import CFG
from .data import batch, digest
from .matrix import Matrix
from .train import update


def addresses(streams):
    # Every fit parent is excluded from BOTH seeds' verification pilots.
    seeds = CFG["seeds"]
    n = CFG["pilot"]
    cfg = CFG["calibration"]
    need = cfg["warmup"] + cfg["measure_steps"]
    if need % 4 or n % 4 or cfg["warmup"] >= n:
        raise ValueError("unbalanced probe design")
    reserved = np.concatenate([streams[s][:n, :, 0].ravel() for s in seeds])
    out = {}
    for s in seeds:
        plan = streams[s]
        count = CFG["pairs"]
        first = plan[:n]
        # Keep all address fields, including suffix and hole, from the sealed train schedule.
        flat = plan.reshape(-1, 5)
        _, idx = np.unique(flat[:, 0], return_index=True)
        subset = flat[np.sort(idx)]
        subset = subset[~np.isin(subset[:, 0], reserved)]
        probe = np.empty((need, count, 5), dtype=plan.dtype)
        for j, width in enumerate((4, 8, 16, 32)):
            rows = subset[subset[:, 3] == width][: need // 4 * count]
            if len(rows) != need // 4 * count:
                raise ValueError("not enough disjoint training parents for calibration")
            probe[j::4] = rows.reshape(-1, count, 5)
        assert not np.isin(probe[:, :, 0], reserved).any()
        assert len(np.unique(probe[:, :, 0])) == need * count
        assert len(np.unique(first[:, :, 0])) == n * count
        out[str(s)] = (probe, first)
    return out


def propose(shares):
    # Both seeds, equal steps. Halfway in log scale. Normalize INSIDE the bounds.
    ref = np.array(CFG["weights"], dtype="f8")
    cfg = CFG["calibration"]
    if cfg["policy"] != "bounded_sqrt_dual_seed_tv_v1":
        raise ValueError("unknown calibration rule")
    lo, hi = cfg["min_multiplier"], cfg["max_multiplier"]
    s = np.asarray(shares, dtype="f8")
    if (
        s.shape != (len(CFG["seeds"]), 5)
        or not np.isfinite(s).all()
        or (s <= 0).any()
        or not np.allclose(s.sum(1), 1)
    ):
        raise ValueError("invalid or absent task signal in reference D")
    scale = np.sqrt(ref / s.mean(0))
    left, right = 0.0, hi / scale.min()
    for _ in range(80):
        mid = (left + right) / 2
        if (ref * np.clip(mid * scale, lo, hi)).sum() > 1:
            right = mid
        else:
            left = mid
    w = ref * np.clip((left + right) / 2 * scale, lo, hi)
    if abs(w.sum() - 1) > 1e-10:
        raise ArithmeticError("normalization failed")
    return w.tolist()


def summary(record, n):
    x = np.asarray(record["trace"], dtype="f8")
    if x.shape != (n, 61) or not np.isfinite(x).all():
        raise ValueError("invalid pilot trace")
    # The update log stores weighted trunk norms, shares, signed projections and actual descent.
    norm = x[:, 11:16]
    if (
        (norm < 0).any()
        or (norm.sum(1) <= 0).any()
        or not np.allclose(
            norm / norm.sum(1)[:, None], x[:, 16:21], atol=1e-10, rtol=1e-9
        )
    ):
        raise ValueError("invalid gradient measurements")
    use = x[CFG["calibration"]["warmup"] :]
    share = use[:, 16:21]
    if (share.mean(0) <= 0).any():
        raise ValueError("missing D signal")
    tv = abs(share - np.array(CFG["weights"])).sum(1) / 2
    return dict(
        mean_share=share.mean(0).tolist(),
        mean_distance=float(tv.mean()),
        signed=use[:, 21:26].mean(0).tolist(),
        against_update=(use[:, 51:56] < 0).mean(0).tolist(),
        delta_norms=use[:, 59:61].mean(0).tolist(),
        clip_fraction=float((use[:, 5] > CFG["clip"]).mean()),
    )


def proposal(fit):
    c = CFG["calibration"]
    stats = {
        str(s): summary(fit[str(s)], c["warmup"] + c["measure_steps"])
        for s in CFG["seeds"]
    }
    return propose([v["mean_share"] for v in stats.values()]), stats


def decide(runs):
    weights, fit = proposal(runs["fit"])
    after = {}
    for seed in CFG["seeds"]:
        k = str(seed)
        records = [runs[stage][k] for stage in ("fit", "original", "candidate")]
        if len({r["initial"] for r in records}) != 1:
            raise ValueError("unpaired initialization")
        if records[1]["addresses"] != records[2]["addresses"]:
            raise ValueError("unpaired verification")
        for r, w in zip(records, [CFG["weights"], CFG["weights"], weights]):
            if r["weights"] != w:
                raise ValueError("weights in pilot do not match proposal")
        a, b = (summary(r, CFG["pilot"]) for r in records[1:])
        after[k] = dict(
            original=a, candidate=b, closer=b["mean_distance"] < a["mean_distance"]
        )
    selected = "candidate" if all(r["closer"] for r in after.values()) else "original"
    return dict(
        reference=CFG["weights"],
        candidate=weights,
        selected=selected,
        weights=weights if selected == "candidate" else CFG["weights"],
        fit=fit,
        verification=after,
    )


def probe(q, seq, seed, weights):
    # D alone has both gradient gates open. Its parameters and optimizer are private.
    t = Matrix(seed, q.device, weights)
    addr = torch.as_tensor(seq, device=q.device)
    log = []
    for item in addr:
        row, _ = update(
            t.nets["D"],
            t.opts["D"],
            batch(q, item),
            CFG["arms"]["D"],
            weights=t.weights,
        )
        log.append(row)
    return dict(
        weights=list(t.weights),
        addresses=digest(seq),
        initial=t.initial,
        final=t.hashes()["D"],
        trace=log,
    )


def calibrate(train, streams, device):
    panels = addresses(streams)
    q = torch.tensor(train.q, device=device)

    def run(i, w):
        return {k: probe(q, seq[i], int(k), w) for k, seq in panels.items()}

    fit = run(0, CFG["weights"])
    w, _ = proposal(fit)
    runs = dict(fit=fit, original=run(1, CFG["weights"]), candidate=run(1, w))
    return dict(runs=runs, decision=decide(runs))


def report(d):
    print("D gradient shares: path delta mask relation pair", flush=True)
    print(
        "Reference weights",
        d["reference"],
        "single proposal",
        d["candidate"],
        flush=True,
    )
    for seed, z in d["verification"].items():
        print(
            "Seed",
            seed,
            "original",
            np.round(z["original"]["mean_share"], 4).tolist(),
            "candidate",
            np.round(z["candidate"]["mean_share"], 4).tolist(),
            "distance",
            round(z["original"]["mean_distance"], 5),
            "->",
            round(z["candidate"]["mean_distance"], 5),
            flush=True,
        )
    print(
        "Locked weights",
        d["selected"],
        d["weights"],
        "for both seeds and all four arms",
        flush=True,
    )


def validate(obj, streams):
    runs = obj["runs"]
    for k, (a, b) in addresses(streams).items():
        if runs["fit"][k]["addresses"] != digest(a) or runs["original"][k][
            "addresses"
        ] != digest(b):
            raise ValueError("unsealed probe addresses")
    expected = decide(runs)
    if expected != obj["decision"]:
        raise ValueError("loss calibration decision changed")
    return expected["weights"]


def locked(plan):
    if plan["protocol"] != CFG:
        raise ValueError("protocol changed")
    if plan["synthetic"] and "calibration" not in plan:
        return CFG["weights"]
    return plan["calibration"]["decision"]["weights"]
