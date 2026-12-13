"""Post-training development evaluation from serialized scale rows. No trained query heads."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .common import ROOT, save_json
from .inference import encode, search
from .topics import describe, events


def event_panel(m, split):
    a, _ = events(m, split, 1)
    if not a:
        raise ValueError("Event panel empty")
    rows = [(i, j) for i, j, _, _ in a]
    y = np.asarray([label for _, _, label, _ in a])
    product = np.array([m.runs[i][0] for i, j in rows])
    paths = np.stack([m.get(k, 512)["value"][-256:, :4] for k in rows])
    t = np.array([m.get(k, 512)["time"][[0, -1]] for k in rows])
    return dict(
        addr=np.array(rows),
        label=y,
        product=product,
        start=t[:, 0],
        end=t[:, 1],
        block=t[:, 1] // (28 * 1440),
        direction=np.array([d for *_, d in a]),
        ohlc=paths,
    )


def normalize(a):
    return a / np.maximum(1.0e-12, np.linalg.norm(a, axis=1, keepdims=True))


def features(p):
    price = p["ohlc"]
    c = np.log(price[:, :, 3]) * 1e4
    close = c - c[:, :1]
    norm = normalize(c - c.mean(1, keepdims=True))
    stats = np.column_stack(
        [
            close[:, -1],
            np.ptp(c, 1),
            c[:, -1] - c.min(1),
            c[:, -1] - c.max(1),
            np.linalg.norm(np.diff(c), axis=1),
        ]
    )
    # Fixed independent random convolution kernels, max and positive proportion.
    rng = np.random.default_rng(314)
    cols = []
    for _ in range(32):
        w = rng.normal(size=7)
        w -= w.mean()
        step = int(rng.choice([1, 2, 4, 8, 16]))
        v = sum(t * norm[:, j * step : 256 - (6 - j) * step] for j, t in enumerate(w))
        cols.extend((v.max(1), (v > 0).mean(1)))
    return dict(
        net=close[:, -1:],
        stats=stats,
        segments=describe(c),
        normalized=norm,
        fixed=np.round(np.log(price / price[:, :1, :1]) * 1e5)
        .clip(-32767, 32767)
        .reshape(len(price), -1),
        random_conv=np.column_stack(cols),
    )


def standardize(x, y):
    mu = x.mean(0)
    sd = np.maximum(1e-6, x.std(0))
    return (x - mu) / sd, (y - mu) / sd


def nearest(train, test, a, b, learned=False):
    """Rank independently of event labels. Noneligible histories never enter the top ten."""
    if not learned:
        a, b = standardize(a, b)
    neighbors = []
    for i in range(0, len(b), 256):
        z = b[i : i + 256]
        if learned:
            dist = search(z, a)
        else:
            dist = np.sum(a * a, 1)[None, :] - 2 * z @ a.T
        valid = (train["product"][None, :] != test["product"][i : i + 256, None]) & (
            train["end"][None, :] < test["start"][i : i + 256, None]
        )
        if np.any(valid.sum(1) < 10):
            raise ValueError("Insufficient eligible neighbors")
        dist[~valid] = np.inf
        neighbors.append(np.argsort(dist, axis=1, kind="stable")[:, :10])
    nn = np.concatenate(neighbors)
    return np.sign(train["label"][nn].sum(1) - 5) * 0.5 + 0.5, nn


def nested(y):
    rng = np.random.default_rng(214)
    ids = [rng.permutation(np.flatnonzero(y == c)) for c in [0, 1]]
    n = min(map(len, ids))
    if n < 512:
        raise ValueError("Insufficient event support")
    return np.stack([i[:n] for i in ids], axis=1).reshape(-1)[:1024]


def ridge(a, b, labels, order, n):
    idx = order[:n]
    x, test = standardize(a[idx], b)
    y = labels[idx].astype(float) * 2 - 1
    reg = 0.01 * n
    if n < len(x.T):
        w = x.T @ np.linalg.solve(x @ x.T + reg * np.eye(n), y)
    else:
        w = np.linalg.solve(x.T @ x + reg * np.eye(x.shape[1]), x.T @ y)
    return 0.5 + 0.5 * np.sign(test @ w)


def hits(pred, y):
    return 1 - np.abs(pred - y)


def ba(correct, y):
    if not all((y == v).any() for v in (0, 1)):
        raise ValueError("Single class")
    return float(np.mean([correct[y == v].mean() for v in (0, 1)]))


def compare(a, b, y, blocks):
    diff = hits(a, y) - hits(b, y)
    unique, indices = np.unique(blocks, return_inverse=True)
    out = {"gain": ba(diff, y), "blocks": len(unique), "support": False}
    if any(len(np.unique(blocks[y == v])) < 8 for v in (0, 1)):
        return out
    rng = np.random.default_rng(675)
    w = rng.multinomial(len(unique), [1 / len(unique)] * len(unique), size=3000)
    rate = []
    for v in (0, 1):
        mask = y == v
        den = w @ np.bincount(indices[mask], minlength=len(unique))
        num = w @ np.bincount(indices[mask], weights=diff[mask], minlength=len(unique))
        rate.append(num / np.where(den > 0, den, np.nan))
    delta = (rate[0] + rate[1]) / 2
    if np.isfinite(delta).sum() < 2850:
        return out
    out.update(
        support=True,
        lower95=float(np.nanquantile(delta, 0.025)),
        upper95=float(np.nanquantile(delta, 0.975)),
        upper975=float(np.nanquantile(delta, 0.9875)),
        lower975=float(np.nanquantile(delta, 0.0125)),
    )
    return out


def subset(p, idx):
    return {k: v[idx] for k, v in p.items()}


def evaluate_arrays(train, test, a, b, dest):
    # Baseline selection uses an earlier-to-later split inside TRAIN only.
    # The new development event lags do not influence representation training.
    y = test["label"]
    ft, fv = features(train), features(test)
    cutoff = np.sort(train["end"])[len(a) * 7 // 10]
    early = train["end"] < cutoff
    late = train["start"] > cutoff
    e, later = subset(train, early), subset(train, late)
    sel = nested(e["label"])
    order = nested(train["label"])
    choice = {"search": {}, "probe": {}}
    for k, x in ft.items():
        p = nearest(e, later, x[early], x[late])[0]
        choice["search"][k] = ba(hits(p, later["label"]), later["label"])
        p = ridge(x[early], x[late], e["label"], sel, 1024)
        choice["probe"][k] = ba(hits(p, later["label"]), later["label"])
    baseline = {k: max(v, key=v.get) for k, v in choice.items()}
    pred, nn = nearest(train, test, a, b, True)
    variants = {k: nearest(train, test, x, fv[k])[0] for k, x in ft.items()}
    costs = {
        "search": {
            "model": ba(hits(pred, y), y),
            **{k: ba(hits(v, y), y) for k, v in variants.items()},
        }
    }
    ref = variants[baseline["search"]]
    checks = {"search": compare(pred, ref, y, test["block"])}
    arrays = {
        "query": test["addr"],
        "bank": train["addr"],
        "indices": nn,
        "search": pred,
        "label": y,
        "block": test["block"],
        "search_ref": ref,
        "training_indices": order,
        "baseline_labels": train["label"],
    }
    for n in (64, 256, 1024):
        p = ridge(a.astype(float), b.astype(float), train["label"], order, n)
        alt = {k: ridge(x, fv[k], train["label"], order, n) for k, x in ft.items()}
        costs[str(n)] = {
            "model": ba(hits(p, y), y),
            **{k: ba(hits(v, y), y) for k, v in alt.items()},
        }
        arrays["probe" + str(n)] = p
        if n == 1024:
            arrays["probe"] = p
            arrays["probe_ref"] = alt[baseline["probe"]]
            checks["probe"] = compare(p, arrays["probe_ref"], y, test["block"])

    # Mark a paired stress subset without altering the primary denominator.
    def train_bins(k, i):
        cuts = np.quantile(ft[k][:, i], np.arange(1, 5) / 5)
        return np.searchsorted(cuts, fv[k][:, i], side="right")

    groups = {}
    for i, (d, netbin, volbin) in enumerate(
        zip(test["direction"], train_bins("net", 0), train_bins("stats", -1))
    ):
        groups.setdefault((d, netbin, volbin), [[], []])[y[i]].append(i)
    pair = [
        i for left, right in groups.values() for tup in zip(left, right) for i in tup
    ]
    arrays["stress"] = np.array(pair, dtype=int)
    stress = (
        {
            k: ba(hits(arrays[k][pair], y[pair]), y[pair])
            for k in ("search", "search_ref", "probe", "probe_ref")
        }
        if pair
        else {}
    )
    # Fixed diagnostic comparisons, excluded from selection.
    rng = np.random.default_rng(651)
    shuffled = train["label"].copy()
    shuffled[order] = rng.permutation(shuffled[order])
    arrays["permuted_labels"] = ridge(
        a.astype(float), b.astype(float), shuffled, order, 1024
    )
    arrays["wrong_state"] = np.roll(arrays["probe"], 1)
    proj = rng.normal(size=(256, 256)) / 16
    means = a[order].astype(float).mean(0)
    scale = np.maximum(1.0e-6, a[order].astype(float).std(0))

    def random_layer(z):
        return np.maximum(0, ((z - means) / scale) @ proj)

    arrays["nonlinear"] = ridge(
        random_layer(a), random_layer(b), train["label"], order, 1024
    )
    costs["controls"] = {
        k: ba(hits(arrays[k], y), y)
        for k in ("permuted_labels", "wrong_state", "nonlinear")
    }
    np.savez_compressed(dest / "answers.npz", **arrays)
    results = {
        "n": len(y),
        "bank": len(a),
        "labels": np.bincount(y).tolist(),
        "selection_train": choice,
        "selected": baseline,
        "scores": costs,
        "comparisons": checks,
        "matched_n": len(pair),
        "matched": stress,
    }
    save_json(dest / "transfer.json", results)
    return results


def transfer(m, net, device, dest):
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for split in ("train", "development"):
            panel = event_panel(m, split)
            values = encode(net.encoder, m, panel["addr"], device, scale=256, chunk=16)
            np.savez(dest / f"{split}-vectors.npz", vector=values, addr=panel["addr"])
            np.savez(Path(tmp) / f"{split}.npz", **panel)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(
            [sys.executable, "-B", "-m", "src.transfer", str(dest.resolve()), tmp],
            env=env,
            cwd=ROOT,
            check=True,
        )
    return json.loads((dest / "transfer.json").read_text())


def from_disk(dest, tmp):
    # The fresh scorer has no model, no weights and no GPU. OHLC serves
    # baseline methods and audit strata; learned ranking receives only saved vectors.
    arrays = []
    panels = []
    for split in ("train", "development"):
        with np.load(tmp / f"{split}.npz", allow_pickle=False) as f:
            panels.append(dict(f))
        with np.load(dest / f"{split}-vectors.npz", allow_pickle=False) as f:
            if (
                not np.array_equal(f["addr"], panels[-1]["addr"])
                or f["vector"].dtype != np.float16
            ):
                raise ValueError("Wrong saved scope identity or precision")
            arrays.append(f["vector"].astype("f4"))
    return evaluate_arrays(*panels, *arrays, dest)


if __name__ == "__main__":
    from_disk(Path(sys.argv[1]), Path(sys.argv[2]))
