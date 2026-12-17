"""Matched direct-cosine retrieval. No learned head, no test calibration."""

import io
import numpy as np
import torch
from .relative import restore
from .synthetic import TASKS
from .lift import reflection


def choices(rep, labels):
    r = rep.reshape(len(labels), 7, -1)
    r = r / np.maximum(np.linalg.norm(r, axis=2, keepdims=True), 1.0e-14)
    scores = (r[:, 0:1] * r[:, 1:]).sum(2)
    winners = scores == scores.max(1, keepdims=True)
    return winners[np.arange(len(labels)), labels] / winners.sum(1)


def fixed(x):
    # Three competitive controls in addition to an untrained encoder.
    yield "raw", np.arcsinh(x)
    c = (x[..., 0] + x[..., 1]).cumsum(1)
    yield "path", c - c.mean(1, keepdims=True)

    def shape(y):
        v = y - y.mean(1, keepdims=True)
        return v / np.maximum(1e-12, np.linalg.norm(v, axis=1, keepdims=True))

    pieces = []
    for n in (8, 16, 32):
        for field in (
            x[..., 0] + x[..., 1],
            np.arcsinh(abs(x[..., 1]) + x[..., 2] + x[..., 3]),
        ):
            pieces.append(shape(field.reshape(len(x), -1, n).mean(2)))
    yield "multiscale", np.concatenate(pieces, 1)


def flatten(x):
    return x.reshape(-1, 512, 4)


@torch.no_grad()
def assess(memory, sets, controls=False):
    scores = {}
    error = 0.0
    abs_error = 0.0
    changed = 0
    equiv_error = 0.0
    covered = 0
    for kind, xx, labels in sets:
        x = flatten(xx)
        if controls:
            for method, z in fixed(x):
                scores[method + "_" + kind] = choices(z, labels)
        chunks = []
        for i in range(0, len(x), 96):
            v = torch.from_numpy(x[i : i + 96])
            enc = memory(v)
            if not torch.isfinite(enc).all():
                raise ValueError("nonfinite state")
            # Only a serialized full vector crosses the boundary.
            f = io.BytesIO()
            np.save(f, enc.numpy(), allow_pickle=False)
            f.seek(0)
            saved = np.load(f, allow_pickle=False)
            chunks.append(saved)
            if memory.symmetry:
                equiv_error = max(
                    equiv_error,
                    float((memory(reflection(v)) - reflection(enc)).abs().max()),
                )
            restored = memory.inverse(torch.from_numpy(saved)).numpy()
            if not np.isfinite(restored).all():
                raise ValueError("nonfinite inverse")
            error = max(error, float(abs(v.numpy() - restored).max()))
            # first gap is mathematically zero. Roundoff in zero wicks can
            # be negative. No clamping or anchor leakage in these comparisons.
            anchor = np.full(len(v), 100000.0)
            true = restore(v.numpy(), anchor)
            g, b, u, d = restored.transpose(2, 0, 1) / 10000
            c = (g + b).cumsum(1)
            o = c - b
            actual = anchor[:, None, None] * np.exp(
                np.stack([o, np.maximum(o, c) + u, np.minimum(o, c) - d, c], -1)
            )
            abs_error = max(abs_error, float(abs(actual - true).max()))
            changed += int(np.sum(np.rint(actual * 1e4) != np.rint(true * 1e4)))
            covered += actual.size
        saved_all = np.concatenate(chunks)
        scores[kind] = choices(saved_all, labels)
        reflected = reflection(torch.from_numpy(saved_all)).numpy()
        for tag, part in [
            ("even_", saved_all + reflected),
            ("odd_", saved_all - reflected),
        ]:
            scores[tag + kind] = choices(part, labels)
    return scores, dict(
        max_abs_log_bp=error,
        reflection_error=equiv_error if memory.symmetry else None,
        max_abs_price_error=abs_error,
        changed_1e4=changed,
        fields=covered,
    )


def join(rows, prefix=""):
    return np.stack([rows[prefix + k] for k in TASKS])


def summary(a):
    return dict(tasks=a.mean(1).tolist(), macro=float(a.mean()))


def paired(a, b):
    d = a - b
    rng = np.random.default_rng(1328)
    means = [rng.choice(row, (2000, len(row))).mean(1) for row in d]
    return dict(
        **summary(d), ci95=np.quantile(np.mean(means, axis=0), [0.025, 0.975]).tolist()
    )


def decide(series, market):
    rows = {}
    for seed, s in series.items():
        ref = {m: join(s["initial"], m + "_") for m in ("raw", "path", "multiscale")}
        best = max(ref, key=lambda s: ref[s].mean())
        plain, eq = join(s["plain"]), join(s["equivariant"])
        delta = paired(eq, plain)
        learning = paired(eq, join(s["eq_init"]))
        fixed = paired(eq, ref[best])
        signal = bool(
            learning["macro"] >= 0.05
            and learning["ci95"][0] > 0
            and eq.mean() >= 0.35
            and fixed["macro"] >= -0.05
            and delta["macro"] >= 0.02
            and delta["ci95"][0] > 0
            and min(delta["tasks"][:2]) >= -0.05
            and delta["tasks"][2] >= 0.05
        )
        rows[seed] = dict(
            fixed={k: summary(v) for k, v in ref.items()},
            models={
                k: {
                    (prefix or "full"): summary(join(v, prefix))
                    for prefix in ("", "even_", "odd_")
                }
                for k, v in s.items()
            },
            vs_plain=delta,
            vs_initial=learning,
            vs_best=fixed,
            signal=signal,
        )
    common = sum(
        all(r["vs_initial"]["tasks"][j] > 0 for r in rows.values()) for j in range(3)
    )
    ok = all(r["signal"] for r in rows.values()) and common >= 2
    return dict(
        per_seed=rows,
        qualified=["equivariant"] if ok else [],
        market_support=bool(market["blocks"] >= 20 and max(market["lower95"]) > 0.5),
    )
