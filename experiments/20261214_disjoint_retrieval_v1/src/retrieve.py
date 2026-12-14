"""Frozen retrieval. Score construction is separate from matching against labels."""

import numpy as np
import torch
from .cases import labels, deviations
from .layout import Anchored
from .model import Arithmetic, Memory


def cosine(paths):
    vec = paths.reshape(len(paths), 9, -1).astype(float)
    unit = vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-15)
    return np.sum(unit[:, :1] * unit[:, 1:], axis=2)


def rank(scores, answer, tags=None):
    if not np.isfinite(scores).all() or scores.shape != (len(answer), 8):
        raise ValueError("invalid scores")
    row = np.arange(len(answer))
    gap = scores[row, answer, None] - scores
    win = (gap > 1e-12).astype(float) + 0.5 * (np.abs(gap) <= 1e-12)
    top = (scores.max(1, keepdims=True) - scores) <= 1e-12
    hit = top[row, answer] / top.sum(1)
    desc = dict(hit=hit, pair=(win.sum(1) - 0.5) / 7)
    if tags is not None:
        for name, bit in [("order", 4), ("duration", 2), ("crossing", 1)]:
            match = tags[:, 1:] == (tags[:, :1] ^ bit)
            if not (match.sum(1) == 1).all():
                raise ValueError("missing twin")
            desc[name] = win[match]
    return desc


def boot(vector, cfg):
    vector = np.asarray(vector, dtype=float)
    rng = np.random.default_rng(cfg["boot_seed"])
    values = []
    for j in range(0, cfg["boot"], 100):
        i = rng.integers(len(vector), size=(min(100, cfg["boot"] - j), len(vector)))
        values.append(vector[i].mean(1))
    return np.quantile(np.concatenate(values), [0.025, 0.975]).tolist()


def rule_scores(codes):
    bits = np.array([4, 2, 1])
    matches = (codes[..., None] & bits) > 0
    return (matches[:, 1:] == matches[:, :1]).sum(-1).astype(float)


def probe_bits(d, truth, cfg):
    code = labels(d, cfg["thresholds"])
    out = {}
    for name, b in [("order", 4), ("duration", 2), ("crossing", 1)]:
        out[name] = float(((code & b) == (truth & b)).mean())
    out["all"] = float((code == truth).mean())
    return code, out


def coarse(x, codec, z):
    values, _, idx, small = codec.parse(z)
    # Read just the stored DC of each complete cell. The short cells use their own coordinates.
    trend = small.scatter(1, idx, (values[:, :, 0] / (8**0.5)).repeat_interleave(8, 1))
    mean = x.gather(1, idx).reshape(len(x), 63, 8).mean(2)
    control = small.scatter(1, idx, mean.repeat_interleave(8, 1))
    if codec.net.split and not torch.allclose(trend, control, rtol=1e-5, atol=2e-6):
        raise ArithmeticError("mean reference")
    return trend, values, control


@torch.no_grad()
def read_bank(net, blank, x, phase):
    active = Anchored(net, True)
    untrained = Anchored(blank, True)
    low = Arithmetic("low")
    result = {
        k: []
        for k in [
            "raw",
            "slot",
            "address",
            "simple",
            "decoded",
            "initial",
            "initial_raw",
            "initial_slot",
            "initial_address",
            "low",
        ]
    }
    for p, s in zip(x.split(128), phase.split(128), strict=True):
        z = active.encode(p, s).clone().contiguous()
        z0 = untrained.encode(p, s).clone().contiguous()
        if z.shape != (len(p), 192) or z.dtype != torch.float32:
            raise ValueError("budget")
        trend, v, control = coarse(p, active, z)
        base_trend, base_v, _ = coarse(p, untrained, z0)
        for k, t in zip(
            result,
            (
                z,
                v.flatten(1),
                trend,
                control,
                active.decode(z),
                untrained.decode(z0),
                z0,
                base_v.flatten(1),
                base_trend,
                low.decode(low.encode(p)),
            ),
            strict=True,
        ):
            result[k].append(t.cpu())
    return {k: torch.cat(v) for k, v in result.items()}


def curves(net, blank, batch, shift):
    # Perturb query origin alone. No change to queries, candidates or labels.
    x = torch.from_numpy(batch["x"]).flatten(0, 1)
    phase = torch.from_numpy(batch["start"]).clone()
    phase[:, 0] += shift
    h = read_bank(net, blank, x, phase.flatten())
    h["price"] = x
    return {k: v.numpy().reshape(-1, 9, v.size(1)) for k, v in h.items()}


def similarities(values):
    # Deliberately no history IDs, codes, lengths or targets in this function.
    return {
        k: cosine(
            v if k in ("raw", "slot", "initial_raw", "initial_slot") else deviations(v)
        )
        for k, v in values.items()
    }


def blank_model(meta, cfg):
    torch.manual_seed(meta["seed"])
    model = Memory(meta["mode"], cfg["width"])
    return model.eval().requires_grad_(False)


def stability(net, blank, batch, original):
    # Replace the query only, using a different start phase for exactly the same input.
    x = torch.from_numpy(batch["x"][:, 0].copy())
    p = torch.from_numpy(batch["start"][:, 0].copy())
    data = read_bank(net, blank, x, p + 1)
    scores = {}
    for k in ("raw", "slot", "address", "decoded", "initial", "simple"):
        full = original[k].copy()
        full[:, 0] = data[k].numpy()
        scores[k] = cosine(full if k in ("raw", "slot") else deviations(full))
    return scores


def evaluate(net, blank, batch, kind, cfg):
    bank = curves(net, blank, batch, 0)
    scores = similarities(bank)
    if kind != "legs":
        probes = {}
        for k in ("decoded", "low", "initial", "address", "simple", "price"):
            codes, probes[k] = probe_bits(bank[k], batch["labels"], cfg)
            scores["rule_" + k] = rule_scores(codes)
    else:
        probes = {}
    starts = batch["start"] % 8
    scores["phase"] = (starts[:, 1:] == starts[:, :1]).astype(float)
    stats = batch["summary"].copy()
    if kind != "independent":
        if np.ptp(stats[:, 1:], axis=1).max() > 1e-10:
            raise ValueError("shortcut")
        stats[:, 1:] = stats[:, 1:2]
    scale = np.maximum(stats.std(1, keepdims=True), 1e-12)
    scores["summary"] = -(((stats[:, 1:] - stats[:, :1]) / scale) ** 2).sum(2)
    shifted = stability(net, blank, batch, bank)
    return scores, probes, shifted


@torch.no_grad()
def assess(net, blank, batch, kind, cfg):
    scores, probes, shifted = evaluate(net, blank, batch, kind, cfg)
    labels0 = None if kind == "legs" else batch["labels"]
    truth = batch["answer"]
    rows = {k: rank(s, truth, labels0) for k, s in scores.items()}
    summary = {}
    for k, v in rows.items():
        summary[k] = {a: float(b.mean()) for a, b in v.items()}
        if k in shifted:
            summary[k]["origin_plus_one"] = float(rank(shifted[k], truth)["hit"].mean())
            summary[k]["winner_changed"] = float(
                (scores[k].argmax(1) != shifted[k].argmax(1)).mean()
            )
    # Training credit is a paired contrast, never inferred from absolute accuracy.
    contrasts = {}
    for method in ["raw", "slot", "address", "decoded"]:
        vals = rows[method]
        tests = {m: boot(t, cfg) for m, t in vals.items()}
        gains = {}
        for ref in (
            "initial" if method == "decoded" else "initial_" + method,
            "simple",
            "low",
            "price",
        ):
            delta = vals["hit"] - rows[ref]["hit"]
            gains[ref] = dict(mean=float(delta.mean()), interval=boot(delta, cfg))
        contrasts[method] = dict(ci95=tests, gains=gains)
    return dict(
        metrics=summary,
        contrasts=contrasts,
        probes=probes,
        scores={k: s.tolist() for k, s in scores.items()},
        shifted={k: s.tolist() for k, s in shifted.items()},
    )


def decide(records, cfg):
    g = cfg["limits"]
    out = {}
    for kind in cfg["panels"]:
        result = {}
        for method in ("raw", "slot", "address", "decoded"):
            per = {}
            for seed in cfg["seeds"]:
                rec = records[f"{seed}-split"][kind]
                m = rec["metrics"][method]
                ci = rec["contrasts"][method]["ci95"]
                tests = dict(
                    top=m["hit"] >= g["top"] and ci["hit"][0] > 1 / 8,
                    pair=m["pair"] >= g["all_pairs"] and ci["pair"][0] > 0.5,
                    phase=m["origin_plus_one"] >= m["hit"] - g["phase_cost"],
                )
                if kind != "legs":
                    for k in ("order", "duration", "crossing"):
                        tests[k] = m[k] >= g["each"] and ci[k][0] > 0.5
                advantages = {
                    k: t["mean"] >= g["advantage"] and t["interval"][0] > 0
                    for k, t in rec["contrasts"][method]["gains"].items()
                }
                per[str(seed)] = dict(
                    checks=tests,
                    advantages=advantages,
                    readable=all(tests.values()),
                    learned=all(tests.values()) and all(advantages.values()),
                )
            result[method] = dict(
                seeds=per,
                accessible=all(a["readable"] for a in per.values()),
                superior=all(a["learned"] for a in per.values()),
            )
        out[kind] = result
    return out
