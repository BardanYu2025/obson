"""Rank eight earlier candidates with fixed, auditable reductions of binary witnesses."""

import numpy as np
import torch
from torch.nn import functional as F
from .model import Arithmetic
from .probe import parsed, margin

TASKS = ("duration", "visits", "timing")
SWITCHES = {
    "side": ("up_duration", "down_duration"),
    "question": ("up_duration", "up_visits"),
}
BASELINES = ("initial", "decoded", "coarse", "low")
METHODS = ("reader", *BASELINES, "cosine", "shifted", "truth")


def events(bits):
    if bits.shape[-1] != 510 or bits.dtype != np.bool_:
        raise ValueError("need 510 interior predicates")
    v = bits.reshape(-1, 510)
    first = np.diff(v.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    i, start = np.where(first == 1)
    j, stop = np.where(first == -1)
    if not np.array_equal(i, j):
        raise ValueError("invalid witness")
    length = np.zeros(len(v), dtype=np.int64)
    np.maximum.at(length, i, stop - start)
    begin = np.full(len(v), 510, dtype=np.int64)
    tied = length[i] == stop - start
    np.minimum.at(begin, i[tied], start[tied])
    begin[length == 0] = 0
    values = dict(
        duration=length,
        visits=np.bincount(i, minlength=len(v)),
        timing=v[:, :255].sum(1) - v[:, 255:].sum(1),
        start=begin,
        end=begin + length,
    )
    return {k: a.reshape(bits.shape[:-1]) for k, a in values.items()}


def winners(x):
    gap = np.abs(x[:, :8] - x[:, 8:])
    return gap == gap.min(1, keepdims=True)


def credit(pred, gold):
    return (pred & gold).sum(1) / pred.sum(1)


def joint(a, b, x, y):
    # One random priority order breaks both ties. Condition on the first
    # member in the union. Joint credit on disjoint gold sets only.
    valid = ~(x & y).any(1)
    total = (a & x & ~b).sum(1) * credit(b, y) + (b & y & ~a).sum(1) * credit(a, x)
    return np.where(valid, total / (a | b).sum(1), np.nan)


def evidence(bits, target, ev, truth):
    # Measure query evidence. An absent gold interval has no IoU.
    x = bits[:, 8]
    y = target[:, 8]

    def starts(a):
        return a & ~np.pad(a[:, :-1], ((0, 0), (1, 0)))

    u = starts(x)
    v = starts(y)

    def q(d, k):
        return d[k][:, 8]

    inter = np.maximum(
        0,
        np.minimum(q(ev, "end"), q(truth, "end"))
        - np.maximum(q(ev, "start"), q(truth, "start")),
    )
    union = q(ev, "duration") + q(truth, "duration") - inter
    present = q(truth, "duration") > 0
    return dict(
        correct=int((x == y).sum()),
        count=int(x.size),
        positive=int(y.sum()),
        tp=int((u & v).sum()),
        found=int(u.sum()),
        actual=int(v.sum()),
        iou=float((inter[present] / union[present]).sum()),
        support=int(present.sum()),
    )


def predict(codec, probe, x, ordinals, h, primary):
    codec_out = codec.encode(x, ordinals)
    data = parsed(codec, codec_out)
    labels = {}
    if primary:
        restored = codec.decode(codec_out)
        low = Arithmetic("low")
        compressed = low.decode(low.encode(x))
    for tag, sign in (("up", 1.0), ("down", -1.0)):
        side = torch.full((len(x), 1), sign)
        logits = probe(data, side, h)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite scores")
        one = {"reader": logits > 0}
        if primary:
            for method, src in (
                ("decoded", restored),
                ("low", compressed),
                ("coarse", data[2]),
                ("truth", x),
            ):
                one[method] = margin(src, side, h)[:, :510] > 0
        for method, v in one.items():
            labels[method + "_" + tag] = v.numpy()
    return codec_out, labels


@torch.no_grad()
def collect(codec, probe, batch, height, primary):
    x = torch.from_numpy(batch["x"])
    ordinals = torch.from_numpy(batch["start"])
    chunks = {}
    for i in range(0, len(x), 64):
        a = x[i : i + 64]
        b = ordinals[i : i + 64]
        z, labels = predict(codec, probe, a.flatten(0, 1), b.flatten(), height, primary)
        values = {k: v.reshape(-1, 9, 510) for k, v in labels.items()}
        values["state"] = z.reshape(-1, 9, 192).numpy()
        if primary:
            _, off = predict(codec, probe, a[:, 8], b[:, 8] + 1, height, False)
            for tag in ("up", "down"):
                values["shifted_" + tag] = off["reader_" + tag]
        for k, v in values.items():
            chunks.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in chunks.items()}


def score(primary, initial):
    z = torch.from_numpy(primary["state"]).double()
    raw = F.cosine_similarity(z[:, :8], z[:, 8:], dim=-1).numpy()
    nearest = raw == raw.max(1, keepdims=True)
    ranks = {k: {} for k in METHODS}
    evidence_counts = {k: [] for k in METHODS if k != "cosine"}
    for side in ("up", "down"):
        truth = primary["truth_" + side]
        facts = events(truth)
        for method in METHODS:
            if method == "cosine":
                for name in TASKS:
                    ranks[method][side + "_" + name] = nearest
                continue
            if method == "initial":
                bits = initial["reader_" + side]
            elif method == "shifted":
                bits = primary["reader_" + side].copy()
                bits[:, 8] = primary["shifted_" + side]
            else:
                bits = primary[method + "_" + side]
            ev = events(bits)
            evidence_counts[method].append(evidence(bits, truth, ev, facts))
            for name in TASKS:
                ranks[method][side + "_" + name] = winners(ev[name])
    stats = {}
    for k, counts in evidence_counts.items():
        c = {j: sum(row[j] for row in counts) for j in counts[0]}
        stats[k] = dict(
            accuracy=c["correct"] / c["count"],
            positive_fraction=c["positive"] / c["count"],
            iou=c["iou"] / max(1, c["support"]),
            iou_n=c["support"],
            onset_f1=2 * c["tp"] / max(1, c["found"] + c["actual"]),
            onsets=[c["tp"], c["found"], c["actual"]],
        )
    return ranks, stats


def paired(x, y, draws):
    delta = x - y
    samples = delta[draws]
    mu = np.nanmean(samples, axis=1)
    return [float(np.nanmean(delta)), *np.quantile(mu, [0.025, 0.975]).tolist()]


def summarize(ranks, stats, draws, cfg):
    gold = ranks["truth"]
    ranks["chance"] = {k: np.ones_like(x) for k, x in gold.items()}
    results = {}
    all_scores = {}
    for method, answers in ranks.items():
        values = {k: credit(x, gold[k]) for k, x in answers.items()}
        values["mean"] = np.mean(list(values.values()), axis=0)
        for label, (a, b) in SWITCHES.items():
            values[label] = joint(answers[a], answers[b], gold[a], gold[b])
        all_scores[method] = values
        results[method] = {k: float(np.nanmean(v)) for k, v in values.items()}
        if method in stats:
            results[method].update(stats[method])
    ref = all_scores["reader"]
    controls = {
        method: paired(ref["mean"], all_scores[method]["mean"], draws)
        for method in (*BASELINES, "cosine", "shifted")
    }
    lift = {k: paired(v, all_scores["chance"][k], draws) for k, v in ref.items()}
    n = {k: int(np.isfinite(ref[k]).sum()) for k in SWITCHES}
    phase_flip = float(
        np.mean(
            [
                np.any(ranks["reader"][k] != ranks["shifted"][k], axis=1).mean()
                for k in gold
            ]
        )
    )
    limits = cfg["limits"]
    checks = dict(
        support=min(n.values()) >= limits["min_groups"],
        all_six=all(lift[k][0] >= limits["top_lift"] and lift[k][1] > 0 for k in gold),
        switch=all(
            lift[k][0] >= limits["switch_lift"] and lift[k][1] > 0 for k in SWITCHES
        ),
        localization=stats["reader"]["iou"] >= limits["iou"]
        and stats["reader"]["onset_f1"] >= limits["onset_f1"],
        stable=bool(
            max(ref[k].mean() - all_scores["shifted"][k].mean() for k in gold)
            <= limits["phase_cost"]
        ),
    )
    better = {
        k: controls[k][0] >= limits["advantage"] and controls[k][1] > 0
        for k in BASELINES
    }
    return dict(
        methods=results,
        lift=lift,
        reader_minus_control=controls,
        eligible=n,
        phase_top_set_changed=phase_flip,
        checks=checks,
        advantage=better,
    )


def evaluate(primary, initial, cfg):
    ranks, stats = score(primary, initial)
    draws = np.random.default_rng(cfg["boot_seed"]).integers(
        cfg["n"], size=(cfg["boot"], cfg["n"])
    )
    return summarize(ranks, stats, draws, cfg)


def decide(rows):
    all_results = [d["novel"] for v in rows.values() for d in v["panels"].values()]
    reusable = all(all(d["checks"].values()) for d in all_results)
    added = all(all(d["advantage"].values()) for d in all_results)
    return dict(
        reusable=reusable,
        superior=reusable and added,
        training_increment={
            k: all(d["advantage"][k] for d in all_results) for k in BASELINES
        },
    )
