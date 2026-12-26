"""Order readout and retrieval. Separate original prices from all learned-source probes."""

import numpy as np
import torch

from .identity import CFG
from .inference import batch, decode, device, encode_batch
from .probes import (
    ADDR,
    KINDS,
    WIDTH,
    fit,
    intervals,
    predict,
    report,
    restore,
    state,
    weight_matrix,
)
from .questions import choose, facts, first_hit, variant


def natural_labels(q):
    cells = []
    y = []
    for c in (first_hit(q)[0], global_cell(q)):
        cells.append(c)
        y.append(np.where(c < 0, 0, 2 * (c % 2) - 1))
    first = np.sign(q[:, 255, 3] - q[:, 0, 0])
    second = np.sign(q[:, 511, 3] - q[:, 256, 0])
    y.append(-first * second)
    cells.append(y[-1])
    return np.column_stack(y).astype("i1"), np.column_stack(cells).astype("i1")


def global_cell(q):
    hi, lo = q[:, :, 1].argmax(1), q[:, :, 2].argmin(1)
    return np.where(
        hi == lo, -1, 2 * (q[:, -1, 3] >= q[:, 0, 0]).astype(int) + (hi < lo)
    )


def combine(f):
    return np.column_stack((f.prod(1), f)).astype("i1")


def make(q, rows, quartet):
    if quartet:
        ids, a = choose(q)
        # Four variants adjacent within mother. No variant index goes to the probe.
        q = np.stack([variant(q[ids], a, j) for j in range(4)], 1).reshape(-1, 512, 4)
        addr = np.repeat(a, 4, axis=0)
        y = combine(facts(q, addr))
        assert (y.reshape(-1, 4, 3).sum(1) == 0).all()
        c = y.copy()
        loc = np.eye(16, dtype="f4")[addr - [0, 48]].reshape(len(y), ADDR)
    else:
        ids = np.arange(len(rows))
        y, c = natural_labels(q)
        addr = None
        loc = np.zeros((len(y), ADDR), dtype="f4")
    return (
        q,
        dict(
            ids=ids,
            y=y,
            cell=c,
            loc=loc,
            block=np.array([rows[i][3] for i in ids]),
            prod=np.array([rows[i][0] for i in ids]),
        ),
        addr,
    )


def extract(net, zero, data, tag, quartet):
    rows = data.full[tag, 1]
    q, _ = data.arrays(rows)
    q, d, a = make(q, rows, quartet)
    n = len(q)
    for key in ["learned", "initial", "raw", "normalized"]:
        d[key] = np.zeros((n, WIDTH), dtype="f4")
    d["decoded"] = np.zeros_like(d["y"])
    for s in batch(n):
        x = q[s]
        z = encode_batch(net, x)
        d["learned"][s] = z[:, 3:]
        d["initial"][s] = encode_batch(zero, x)[:, 3:]
        # Identical dimension for the probe. No tick, period, contract, date, or scale channel.
        d["raw"][s, :2048] = np.log(x / x[:, :1, :1]).reshape(len(x), -1) * 1e4
        d["normalized"][s, :2048] = d["raw"][s, :2048] / z[:, 2:3]
        p = decode(net, z)
        d["decoded"][s] = combine(facts(p, a[s])) if quartet else natural_labels(p)[0]
        if s.start % 4096 == 0:
            print(
                "Direct features",
                tag,
                "quartets" if quartet else "natural",
                s.start,
                n,
                flush=True,
            )
    return d


def retrieval(cal, dv, name, dev):
    # Compare to all eligible, different-product calibration candidates in the same direction stratum.
    mid = cal[name].mean(0)

    def unit(a):
        x = a - mid
        return torch.as_tensor(
            x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True)), device=dev
        )

    bank = unit(cal[name])
    target = cal["cell"][:, 0]
    scores = []
    for s in batch(len(dv[name]), 256):
        cell = dv["cell"][s, 0]
        eligible = (
            (dv["prod"][s, None] != cal["prod"][None, :])
            & (target[None, :] >= 0)
            & (cell[:, None] // 2 == target[None, :] // 2)
        )
        valid = cell >= 0
        assert (eligible[valid].sum(1) >= 5).all()
        sim = (unit(dv[name][s]) @ bank.T).cpu().numpy()
        sim[~eligible] = -np.inf
        chosen = np.argpartition(-sim, 4, axis=1)[:, :5]
        found = (target[chosen] == cell[:, None]).mean(1)
        baseline = (eligible & (target[None, :] == cell[:, None])).sum(1) / np.maximum(
            1, eligible.sum(1)
        )
        scores.append(np.column_stack((found, baseline)))
    v = np.concatenate(scores)
    by_cell = [v[dv["cell"][:, 0] == j].mean(0) for j in range(4)]
    return dict(
        cell_macro_top5_and_random=np.mean(by_cell, axis=0).tolist(),
        by_cell=np.array(by_cell).tolist(),
    ), v


def geometry(x):
    u = x.reshape(-1, 4, x.shape[1]).astype(float)
    a, b, c, d = u.transpose(1, 0, 2)

    def norm(z):
        return np.linalg.norm(z, axis=1)

    edges = np.stack([norm(a - b), norm(a - c), norm(b - d), norm(c - d)], 1)
    ref = edges.mean(1)
    return dict(
        same_bytes_rate=float((edges == 0).mean()),
        relative_interaction=np.quantile(
            norm((a - b) - (c - d)) / np.maximum(ref, 1.0e-30), [0.1, 0.5, 0.9]
        ).tolist(),
    )


def control_inputs(d):
    # Deliberately supply the two true facts, never their product. Diagnostic positive control only.
    x = np.zeros((len(d["y"]), WIDTH), dtype="f4")
    x[:, :2] = d["y"][:, 1:]
    return x


def run_heads(cal, dv, quartet, dev, folder):
    kindname = "quartet" if quartet else "natural"
    sources = ["learned", "initial", "raw", "normalized", "permuted"]
    report0 = {k: dv[k] for k in ["ids", "block", "prod", "y", "cell", "decoded"]}
    if quartet:
        cal["oracle"] = control_inputs(cal)
        dv["oracle"] = control_inputs(dv)
        sources.append("oracle")
        report0["location"] = dv["loc"][::4]
    results = dict(
        decoded=report(dv["decoded"], dv["y"], dv["cell"], quartet), heads={}
    )
    for key in sources[:4]:
        if quartet:
            results[key] = geometry(dv[key])
        else:
            results[key], report0["neighbors_" + key] = retrieval(cal, dv, key, dev)
    weight = weight_matrix(cal["y"], cal["cell"])
    for kind in KINDS:
        for seed in CFG["probe_seeds"]:
            prefix = f"{kind}-{seed}"
            print("Frozen probes", kindname, prefix, flush=True)
            vals = {}
            states = {}
            for key in sources:
                src = "learned" if key == "permuted" else key
                x = cal[src]
                if key == "permuted":
                    # Break the feature/label pairing only during fitting.
                    x = x[np.random.default_rng(seed + 271).permutation(len(x))]
                fitted = fit(kind, seed, dev, x, cal["y"], weight, cal["loc"])
                a = predict(fitted, x, cal["loc"])
                b = predict(fitted, dv[src], dv["loc"])
                vals[key] = dict(
                    calibration=report(a, cal["y"], cal["cell"], quartet),
                    development=report(b, dv["y"], dv["cell"], quartet),
                    epoch_loss=fitted[-1],
                )
                report0[prefix + "_" + key] = b
                states[key] = state(fitted)
            path = folder / f"{kindname}-{prefix}.pt"
            torch.save(states, path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            for key in sources:
                src = "learned" if key == "permuted" else key
                replay = predict(
                    restore(saved[key], kind, dev), dv[src][:512], dv["loc"][:512]
                )
                np.testing.assert_array_equal(replay, report0[prefix + "_" + key][:512])
            vals["paired_95"] = {
                k: intervals(
                    report0[prefix + "_learned"],
                    report0[prefix + "_" + k],
                    dv["y"],
                    dv["cell"],
                    dv["block"],
                    quartet,
                )
                for k in ("initial", "raw", "normalized", "permuted")
            }
            results["heads"][prefix] = vals
    np.savez_compressed(folder / f"{kindname}.npz", **report0)
    return results


def semantic(net, zero, data, quartet, folder):
    cal = extract(net, zero, data, "calibration", quartet)
    dv = extract(net, zero, data, "development", quartet)
    return run_heads(cal, dv, quartet, device(net), folder)
