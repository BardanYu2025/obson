"""A single terminal state is the only market representation passed to the scoring readout."""

import gzip
import json
import numpy as np
import torch
from .bank import fields
from .common import ROOT, atomic, identity
from .metrics import paired_evaluation
from .path_loss import log_ohlc
from .scoring import metrics, block_metrics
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


def block_weights(model, z, samples, indices):
    conditioned = model.condition(z)
    gate = []
    for state, s, idx in zip(conditioned, samples, indices):
        # Match the live reader: groups 0..3, each in chronological slot order.
        q = torch.as_tensor(s.query[idx], device=z.device).reshape(4, 16, 10).flip([0])
        features = model.history.detail.features(state.expand(4, -1), q)
        gate.append(model.history.detail.gate(features).squeeze(-1).flip([0]))
    return torch.stack(gate)


def reference_gates(model, corpus, stats, members, n):
    """Training-only per-age means remove market-dependent routing but preserve age preference."""
    if len(members) < n:
        raise ValueError("Incomplete fit panel for gate reference")
    weights = []
    for start in range(0, n, 8):
        group = []
        for sid, end, week in members[start : min(n, start + 8)]:
            sh = corpus.shard(sid)
            if sh.flags[end, 0] != 0 or int((sh.trade_day[end] + 3) // 7) != week:
                raise ValueError("Static gate reference is outside the fit split")
            group.append(sample(sh, end, stats))
        weights.append(
            block_weights(model, model.encode(group), group, [fields(s) for s in group])
        )
    return torch.cat(weights).double().mean(0).flip([0]).float()


@torch.no_grad()
def evaluate(model, corpus, stats, design, folder=None):
    model.eval()
    panel = json.loads(gzip.decompress((ROOT / "configs/panels.json.gz").read_bytes()))
    data = {
        k: []
        for k in (
            "state",
            "query",
            "wall",
            "truth",
            "anchor",
            "week",
            "tick",
            "source",
            "row",
            "endpoint_minute",
            "pre",
            "post",
        )
    }
    weights = []
    static = None
    if hasattr(model.history, "detail") and model.history.detail.mode == "gated":
        static = reference_gates(
            model, corpus, stats, panel["fit"], design["reference_fit_n"]
        )
        data["static_gate_post"] = []
    for start in range(0, len(panel["decision"]), 8):
        samples, indices, tables = [], [], []
        for sid, end, week in panel["decision"][start : start + 8]:
            sh = corpus.shard(sid)
            if sh.flags[end, 0] != 1 or int((sh.trade_day[end] + 3) // 7) != week:
                raise ValueError("Decision address changed")
            s = sample(sh, end, stats)
            idx = fields(s)
            samples.append(s)
            indices.append(idx)
            tables.append((s.query, s.period, s.current, s.block, s.slot, idx))
            for key, value in dict(
                wall=s.geom[idx, 3],
                query=s.query[idx],
                truth=s.physical[idx, :4],
                anchor=s.anchor,
                endpoint_minute=int(sh.time[end]),
                week=week,
                tick=panel["tick_by_source"][str(sid)],
                source=sid,
                row=end,
            ).items():
                data[key].append(value)
        z = model.encode(samples)
        data["state"].extend(z.cpu().numpy())
        answers = model.read_ragged(z, tables)
        if hasattr(model.history, "detail"):
            weights.extend(block_weights(model, z, samples, indices).cpu().numpy())
        if static is not None:
            alternative = model.read_ragged(z, tables, gate_by_block=static)
            for sample_row, (post, _, _) in zip(samples, alternative):
                data["static_gate_post"].append(
                    sample_row.anchor * np.exp(log_ohlc(post).cpu().numpy())
                )
        for s, (post, pre, _) in zip(samples, answers):
            for k, read in (("post", post), ("pre", pre)):
                data[k].append(s.anchor * np.exp(log_ohlc(read).cpu().numpy()))
    arr = {k: np.asarray(v) for k, v in data.items()}
    result = {}
    for key in (
        ("post", "pre", "static_gate_post") if static is not None else ("post", "pre")
    ):
        a = arr[key]
        result[key] = metrics(
            a,
            arr["truth"],
            arr["wall"],
            arr["anchor"],
            arr["tick"],
            arr["week"],
            design,
        )
        parts = block_metrics(a, arr["truth"], arr["wall"], arr["week"])
        result[key].update(parts)
        for field, count in design["expected_support"].items():
            measured = (
                parts[field]["turns"]
                if field in ("interior", "seam")
                else result[key][field]
            )
            if measured != count:
                raise ValueError("Wrong registered support for " + field)
        if {w: x[0] for w, x in parts["interior"]["weekly"].items()} != design[
            "interior_turns_by_week"
        ]:
            raise ValueError("Wrong weekly support")
    if weights:
        g = arr["gate"] = np.asarray(weights)
        result["gate"] = {
            "mean": float(g.mean()),
            "std": float(g.std()),
            "quantiles": np.quantile(g, [0.1, 0.5, 0.9]).tolist(),
            "mean_by_block_old_to_new": g.mean(0).tolist(),
        }
    if static is not None:
        result["gate"]["fit_mean_by_age_block_0_to_3"] = static.cpu().tolist()
    if folder is not None:
        with atomic(folder / "endpoint-evidence.npz") as tmp, tmp.open("wb") as out:
            np.savez_compressed(out, **arr)
    rows = []
    summary = paired_evaluation(model, corpus, stats, 1, design["guard_n"], rows.append)
    result["guards"], result["guard_support"] = guard_metrics(
        rows, summary, design["guard_n"]
    )
    model.eval()
    return result
