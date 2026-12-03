"""A single terminal state is the only market representation passed to the scoring readout."""

import gzip
import json
import numpy as np
import torch
from .adjacent import chain_forward, restore_ohlc
from .bank import fields
from .common import ROOT, atomic, identity
from .metrics import paired_evaluation
from .readout import price_paths
from .scoring import assess, metrics
from .views import sample


def guard_metrics(rows, summary, n):
    if (
        summary["unavailable_tasks"]
        or summary["failed_blocks"]
        or any(summary["failed_price_queries"])
    ):
        raise ValueError("Incomplete validation or failed price reads")
    groups = [[r for r in rows if r["task"] == t] for t in range(3)]
    if list(map(len, groups)) != [n, n, 3 * n]:
        raise ValueError("Unexpected three-task validation support")
    values = {"R": summary["R"], "description": summary["A_trained_mse"]}
    support = {
        "history": [
            [x is not None for x in r["R_terms"]["deployed"]] for r in groups[0]
        ]
    }
    support["addresses"] = [
        [r["task"], r["source"], r["row"], r.get("horizon_minutes")] for r in rows
    ]
    support["description_counts"] = {
        k: v["n"] for k, v in summary["A_by_minutes"].items()
    }
    for field in ("current_body", "upper", "lower"):
        if any(r["protection_failures"][field] for r in groups[0]):
            raise ValueError("Failed protected field: " + field)
        v = [r["protection"][field] for r in groups[0]]
        support[field] = [x is not None for x in v]
        values[field] = np.mean([x for x in v if x is not None])
    if any(r["field_failures"][0] for r in groups[1]):
        raise ValueError("Failed masked close")
    v = [r["absolute"][0] for r in groups[1]]
    support["mask"] = [x is not None for x in v]
    values["mask_close"] = np.mean([x for x in v if x is not None])
    if any(x is None or not np.isfinite(x) for x in values.values()):
        raise ValueError("Undefined validation safeguard")
    return {k: float(v) for k, v in values.items()}, identity(support)


def turns_in_band(pred, truth, wall, start, stop):
    d = np.sign(np.diff(truth[:, start:stop, 3], axis=1))
    s = np.sign(np.diff(pred[:, start:stop, 3], axis=1))
    valid = np.diff(wall[:, start:stop], axis=1) == 1
    d = d * valid
    s = s * valid
    actual = d[:, 1:] * d[:, :-1] < 0
    called = s[:, 1:] * s[:, :-1] < 0
    n = int(actual.sum())
    if not n:
        raise ValueError("No supported turn in age band")
    hits = int((actual & called & (d[:, 1:] == s[:, 1:])).sum())
    return {"turns": n, "called": int(called.sum()), "hits": hits, "recall": hits / n}


@torch.no_grad()
def endpoint_scores(model, corpus, stats, design, folder=None):
    panel = json.loads(gzip.decompress((ROOT / "configs/panels.json.gz").read_bytes()))
    stored = {
        k: [] for k in ("state", "query", "wall", "truth", "anchor", "week", "tick")
    }
    for start in range(0, len(panel["decision"]), 8):
        group = []
        for sid, end, w in panel["decision"][start : start + 8]:
            sh = corpus.shard(sid)
            if sh.flags[end, 0] != 1 or int((sh.trade_day[end] + 3) // 7) != w:
                raise ValueError("Decision address changed")
            s = sample(sh, end, stats)
            ix = fields(s)
            group.append(s)
            for k, v in [
                ("query", s.query[ix]),
                ("wall", s.geom[ix, 3].astype(np.int32)),
                ("truth", s.physical[ix, :4]),
                ("anchor", s.anchor),
                ("week", w),
                ("tick", panel["tick_by_source"][str(sid)]),
            ]:
                stored[k].append(v)
        stored["state"].extend(model.encode(group).cpu().numpy())
    arr = {k: np.asarray(v) for k, v in stored.items()}
    device = model.encoder.terminal.device
    post = []
    pre = []
    for i in range(0, len(arr["state"]), 32):
        z, q, w = (
            torch.as_tensor(arr[k][i : i + 32], device=device)
            for k in ("state", "query", "wall")
        )
        final, direct = price_paths(model, model.history, z, q, w)
        for dst, pred in ((post, final), (pre, direct)):
            dst.extend(
                arr["anchor"][i : i + 32, None, None] * np.exp(pred.cpu().numpy())
            )
    arr.update(post=np.asarray(post), pre=np.asarray(pre))
    result = {}
    for route in ("post", "pre"):
        x = arr[route]
        y = arr["truth"]
        w = arr["wall"]
        result[route] = metrics(
            x, y, w, arr["anchor"], arr["tick"], arr["week"], design
        )
        result[route]["ages"] = {
            label: turns_in_band(x, y, w, a, b)
            for label, a, b in [("33_64", 0, 32), ("17_32", 32, 48), ("1_16", 48, 64)]
        }
    if folder is not None:
        with atomic(folder / "endpoint-evidence.npz") as tmp, tmp.open("wb") as out:
            np.savez_compressed(out, **arr)
    return result


@torch.no_grad()
def local_scores(model, corpus, stats, chains, scales):
    predicted = []
    truth = []
    flat = []
    for address in chains:
        _, y, prices = chain_forward(model, corpus, stats, address, 1, scales, False)
        prev = prices[:-1, 3]
        target = prices[1:]
        predicted.extend(restore_ohlc(prev, y.cpu().numpy()))
        truth.extend(target)
        flat.extend(prev)
    pred = np.asarray(predicted)
    truth = np.asarray(truth)
    last = np.asarray(flat)[:, None]
    err = np.mean(np.abs(pred / truth - 1), axis=0)
    base = np.mean(np.abs(last / truth - 1), axis=0)
    if not np.isfinite(err).all() or not np.isfinite(base).all():
        raise ValueError("Invalid local diagnostic")
    return {
        "pairs": len(truth),
        "mae": err.tolist(),
        "flat_mae": base.tolist(),
        "over_previous_close": [
            float(x / y) if y > 0 else None for x, y in zip(err, base)
        ],
    }


@torch.no_grad()
def evaluate(model, corpus, stats, design, chains, scales, folder=None):
    model.eval()
    result = endpoint_scores(model, corpus, stats, design, folder)
    registered = design["expected_support"]
    observed = result["post"]
    if (
        any(observed[k] != v for k, v in registered.items() if k != "far_turns")
        or observed["ages"]["33_64"]["turns"] != registered["far_turns"]
    ):
        raise ValueError(
            "The decision panel no longer matches its pre-scored raw support"
        )
    rows = []
    summary = paired_evaluation(model, corpus, stats, 1, design["guard_n"], rows.append)
    guards, support = guard_metrics(rows, summary, design["guard_n"])
    model.eval()
    result.update(
        guards=guards,
        guard_support=support,
        local=local_scores(model, corpus, stats, chains, scales),
    )
    return result


def judgement(control, aux, source, design):
    ctl, exp = control["post"], aux["post"]
    checks = assess({"point": ctl, "joint": exp, "source": source}, design)
    checks["relative_checks"] = {
        "control": checks["relative_checks"]["point"],
        "parent_5000": checks["relative_checks"]["source"],
    }
    old, new = (v["ages"]["33_64"] for v in (ctl, exp))
    if old["turns"] != new["turns"] or old["turns"] < 40:
        raise ValueError("Insufficient matched older turns")
    if control["guard_support"] != aux["guard_support"] or set(
        control["guards"]
    ) != set(aux["guards"]):
        raise ValueError("Mismatched historical/description support")
    guards = {
        k: float(aux["guards"][k]) <= v * design["protection_ratio"] + 1e-12
        for k, v in control["guards"].items()
    }
    far_ok = new["recall"] >= old["recall"] + design["far_gain"] - 1e-12
    checks.update(
        far_gain=new["recall"] - old["recall"],
        far_pass=far_ok,
        prior_task_protected=guards,
        effective=bool(checks["effective"] and far_ok and all(guards.values())),
    )
    return checks
