"""Post-training development evaluation from serialized scale rows. No trained query heads."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import challenges
from .common import ROOT, save_json
from .geometry import shape_facts
from .inference import encode
from .panel import panel


def standardize(x, y):
    mu = x.mean(0)
    sd = np.maximum(1e-6, x.std(0))
    return (x - mu) / sd, (y - mu) / sd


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


def compare(a, b, y, blocks, rank=False):
    diff = a - b if rank else hits(a, y) - hits(b, y)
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
        lower_family=float(np.nanquantile(delta, 0.025 / 3)),
    )
    return out


def subset(p, idx):
    return {k: v[idx] for k, v in p.items()}


def features(p):
    raw = np.log(p["ohlc"])
    span = raw[:, :, 1].max(1) - raw[:, :, 2].min(1)
    z = (raw - raw[:, :, 2].min(1)[:, None, None]) / np.maximum(span, 1.0e-10)[
        :, None, None
    ]
    o, h, low, c = z.transpose(2, 0, 1)
    seeded = np.random.default_rng(6218)
    random = []
    for _ in range(32):
        kernel = seeded.normal(size=(5, 4))
        kernel -= kernel.mean(0)
        u = sum((z[:, j : 60 + j] * k).sum(-1) for j, k in enumerate(kernel))
        random.extend([(u > 0).mean(1), u.max(1)])
    x = h.reshape(-1, 8, 8)
    u = low.reshape(-1, 8, 8)
    d = shape_facts(torch.tensor(1.0e4 * raw))[0].numpy()
    index = np.arange(len(z))
    # Coarse shortcut gets the first touch, overall statistics and endpoints, without the detailed path.
    t = p["touch"]
    simple = np.column_stack(
        [
            o[:, 0],
            c[:, -1],
            h.mean(1),
            low.mean(1),
            np.abs(np.diff(c)).sum(1),
            p["first"],
            t / 64,
            z[index, t],
        ]
    )
    return dict(
        shortcut=simple,
        coarse=np.column_stack([o[:, ::8], x.max(2), u.min(2), c[:, 7::8]]),
        full=z.reshape(len(z), -1),
        close=c,
        random_conv=np.column_stack(random),
        facts=d,
    )


def restrict(panel, key):
    use = panel[key] >= 0
    x = subset(panel, use)
    return dict(**x, label=x[key]), use


def matching(train, test):
    """Conditional diagnostic. Direction, activity and net bins fixed from the earlier bank."""

    def code(p):
        result = p["first"].copy()
        for k in ["net", "activity"]:
            cuts = np.quantile(train[k], [1 / 3, 2 / 3])
            result = 3 * result + np.searchsorted(cuts, p[k], side="right")
        return result

    a, b = code(train), code(test)
    selected = []
    for i, g in enumerate(b):
        ok = (
            (a == g)
            & (train["end"] < test["start"][i])
            & (train["product"] != test["product"][i])
        )
        pos = np.flatnonzero(ok & (train["label"] == test["label"][i]))
        neg = np.flatnonzero(ok & (train["label"] != test["label"][i]))
        if min(len(pos), len(neg)) >= 10:
            selected.append((i, pos, neg))
    return selected


def order_accuracy(groups, a, b, learned=False):
    if not learned:
        a, b = standardize(a, b)
    if learned:

        def dist(i, idx):
            return 1 - a[idx] @ b[i]

        for z in (a, b):
            if (
                z.shape[1] != 192
                or not np.isfinite(z).all()
                or np.any(np.linalg.norm(z, axis=1) == 0)
            ):
                raise ValueError("Bad shape")
        a, b = [z / np.linalg.norm(z, axis=1, keepdims=True) for z in (a, b)]
    else:

        def dist(i, idx):
            return np.square(a[idx] - b[i]).sum(1)

    result = []
    for i, pos, neg in groups:
        u = dist(i, pos)
        v = np.sort(dist(i, neg))
        result.append(
            1
            - 0.5
            * (v.searchsorted(u, "left") + v.searchsorted(u, "right")).mean()
            / len(v)
        )
    return np.asarray(result)


def fit_baselines(p):
    # Baseline selection and any fitted constants use TRAIN only, independently for the two uses.
    x, _ = restrict(p, "acceptance")
    cut = np.sort(x["end"])[len(x["end"]) * 7 // 10]
    early = x["end"] < cut
    late = x["start"] > cut
    a, b = subset(x, early), subset(x, late)
    groups = matching(a, b)
    ids = np.array([i for i, _, _ in groups])
    order = nested(a["label"])
    ranked = {}
    linear = {}
    for k, v in features(x).items():
        ranked[k] = ba(order_accuracy(groups, v[early], v[late]), b["label"][ids])
        linear[k] = ba(
            hits(ridge(v[early], v[late], a["label"], order, 1024), b["label"]),
            b["label"],
        )
    return dict(
        search=ranked,
        probe=linear,
        bank=len(a["label"]),
        queries=len(ids),
        matched_counts=np.bincount(b["label"][ids]).tolist(),
    )


def support(train, test):
    from .panel import coverage

    a, _ = restrict(train, "acceptance")
    b, _ = restrict(test, "acceptance")
    groups = matching(a, b)
    ids = np.array([i for i, _, _ in groups])
    return dict(
        train=coverage(train),
        development=coverage(test),
        eligible=len(ids),
        classes=np.bincount(b["label"][ids], minlength=2).tolist(),
        blocks=[len(np.unique(b["block"][ids][b["label"][ids] == v])) for v in (0, 1)],
        min_bank=min(min(len(u), len(v)) for i, u, v in groups),
    )


def evaluate_arrays(
    train, test, bank, query, dest, reversed_rows, root_rows, raw, initial
):
    reference = json.loads((ROOT / "configs/support.json").read_text())["reference"]
    a, ia = restrict(train, "acceptance")
    b, ib = restrict(test, "acceptance")
    for x in (bank, query):
        if not np.isfinite(x).all() or x.shape[1:] != (256,):
            raise ValueError("Bad memory")
    f, g = features(a), features(b)
    groups = matching(a, b)
    ids = np.array([i for i, _, _ in groups])
    y = b["label"][ids]
    t = b["block"][ids]
    z = bank[ia, :192]
    q = query[ib, :192]
    # Query identity and candidate masks stay fixed. No task-trained similarity projection.
    order = nested(a["label"])
    k = reference["search"]
    probe_key = reference["probe"]
    search = order_accuracy(groups, z, q, True)
    base = order_accuracy(groups, f[k], g[k])
    initial_rank = order_accuracy(
        groups, initial[0][ia, :192], initial[1][ib, :192], True
    )
    wrong = order_accuracy(groups, z, np.roll(q, 1, axis=0), True)
    pro_ref = ridge(f[probe_key], g[probe_key], a["label"], order, 1024)
    outcomes = dict(
        query=b["addr"][ids],
        bank=a["addr"],
        label=y,
        block=t,
        search=search,
        search_ref=base,
        initial_rank=initial_rank,
        shifted=wrong,
        probe_ref=pro_ref,
        training_indices=order,
    )
    comparisons = dict(
        search=compare(search, base, y, t, True),
        initial=compare(search, initial_rank, y, t, True),
        shifted=compare(search, wrong, y, t, True),
    )
    scores = dict(
        search=ba(search, y),
        initial=ba(initial_rank, y),
        search_ref=ba(base, y),
        shifted=ba(wrong, y),
        probe_ref=ba(hits(pro_ref, b["label"]), b["label"]),
    )
    for name, key in (("probe", "acceptance"), ("repeat", "repeat")):
        r, i = restrict(train, key)
        s, j = restrict(test, key)
        labels = r["label"]
        truth = s["label"]
        tr = nested(labels)
        u, v = bank[i, :192], query[j, :192]
        for n in (64, 256, 1024):
            pred = ridge(u, v, labels, tr, n)
            scores[f"{name}_{n}"] = ba(hits(pred, truth), truth)
        outcomes[name] = pred
        outcomes[name + "_label"] = truth
        outcomes[name + "_block"] = s["block"]
        outcomes[name + "_query"] = s["addr"]
        outcomes[name + "_train"] = r["addr"][tr]
        alt = ridge(u, np.roll(v, 1, 0), labels, tr, 1024)
        scores[name + "_shifted"] = ba(hits(alt, truth), truth)
        if name == "probe":
            comparisons[name] = compare(pred, pro_ref, truth, s["block"])
            comparisons["probe_shifted"] = compare(pred, alt, truth, s["block"])
    if reversed_rows is not None:
        u, v = reversed_rows
        swapped = order_accuracy(groups, u[ia, :192], v[ib, :192], True)
        outcomes["reversed_evidence"] = swapped
        scores["reversed_evidence"] = ba(swapped, y)
        comparisons["reversed_evidence"] = compare(search, swapped, y, t, True)
    extra, process = challenges.grade(
        train, test, bank, query, *root_rows, *raw, initial
    )
    outcomes.update(extra)
    np.savez_compressed(dest / "answers.npz", **outcomes)
    report = dict(
        comparisons=comparisons,
        reference=reference,
        scores=scores,
        queries=len(ids),
        process=process,
    )
    save_json(dest / "transfer.json", report)
    return report


def transfer(m, net, device, dest, seed, expected):
    from .train import create, fingerprint

    # This instance is discarded. Neither the frozen model nor training RNG is changed.
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        initial, opt = create(net.encoder.arm, seed, device)
    del opt
    if fingerprint(initial) != expected:
        raise ValueError("Untrained encoder does not match this seed")
    initial.eval()
    with np.load(dest / "prices-1.npz", allow_pickle=False) as f:
        addr = f["addresses"]
    # Same standalone 512-bar operation and batch size as the final encoder.
    np.savez(
        dest / "initial-price.npz",
        addr=addr,
        root=encode(initial.encoder, m, addr, device, scale=512, chunk=8),
    )
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for split in ("train", "development"):
            samples = panel(m, split)
            values = encode(net.encoder, m, samples["addr"], device, scale=64, chunk=16)
            samples.update(challenges.extras(m, samples, Path(tmp), split))
            extra = {
                "whole": encode(
                    net.encoder, m, samples["addr"], device, scale=512, chunk=16
                )
            }
            for scale in (64, 512):
                extra[f"initial_{scale}"] = encode(
                    initial.encoder, m, samples["addr"], device, scale=scale, chunk=16
                )
            if net.encoder.ordered:
                try:
                    net.encoder.reverse = True
                    extra["reversed_evidence"] = encode(
                        net.encoder, m, samples["addr"], device, scale=64, chunk=16
                    )
                finally:
                    net.encoder.reverse = False
            np.savez(
                dest / f"{split}-vectors.npz",
                vector=values,
                addr=samples["addr"],
                **extra,
            )
            np.savez(Path(tmp) / f"{split}.npz", **samples)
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
    reversed_rows = []
    roots = []
    raw = []
    initial_64 = []
    initial_512 = []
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
            if f["whole"].dtype != np.float16:
                raise ValueError("Wrong root precision")
            roots.append(f["whole"].astype("f4"))
            for scale, parts in ((64, initial_64), (512, initial_512)):
                buf = f[f"initial_{scale}"]
                if (
                    buf.dtype != np.float16
                    or buf.shape != arrays[-1].shape
                    or not np.isfinite(buf).all()
                ):
                    raise ValueError("Untrained vector problem")
                parts.append(buf.astype("f4"))
            raw.append(
                np.load(tmp / (split + "-ohlc.npy"), mmap_mode="r", allow_pickle=False)
            )
            if not np.array_equal(raw[-1][:, -64:], panels[-1]["ohlc"]):
                raise ValueError("Inconsistent root OHLC")
            if "reversed_evidence" in f:
                reversed_rows.append(f["reversed_evidence"].astype("f4"))
    if len(reversed_rows) != 2:
        raise ValueError("Missing reversed-evidence control")
    return evaluate_arrays(
        *panels, *arrays, dest, reversed_rows, roots, raw, initial_64 + initial_512
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    from_disk(Path(sys.argv[1]), Path(sys.argv[2]))
