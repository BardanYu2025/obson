"""Local arithmetic only. Frozen inputs and labels, no real model execution."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from src.data import Panel, triples
from src.identity import ROOT, SOURCE, check, read, release, sha
from src.questions import TEST, TRAIN, coordinates, labels, prompts, schedule
from src.train import TOTAL, rate

torch.set_num_threads(1)
folder = Path(sys.argv[1])
results = {"code": release()}
for name, item in read(ROOT / "configs/tape.json")["files"].items():
    check(folder / name, item)
ticks = Path(sys.argv[2])
assert sha(ticks) == SOURCE["table_sha"]
p = Panel(folder, read(ticks))
assert p.spec == read(ROOT / "configs/windows.json")
w, r = p.get("write"), p.get("read")
results["rows"] = {k: p.spec[k] for k in ["write", "read"]}


def norm(y):
    y = y - y.mean(-1, keepdims=True)
    return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-7)


def inputs(w, n):
    q = np.log(w.price[:, -n:])
    a = coordinates(torch.from_numpy(q), n).numpy()
    h = q.reshape(len(q), 2, n // 2, 4).mean(-1)
    t = np.linspace(-1, 1, n // 2)
    t = t / np.linalg.norm(t)
    # rank-one projection of the antisymmetric target onto a fixed linear trend
    ramp = (a[:, 1] @ t).prod(-1)
    j = n // 8
    quarter = np.sign(h[:, :, -j:].mean(-1) - h[:, :, :j].mean(-1)).prod(-1)
    return a, ramp, quarter


for seed in (873, 874):
    d = results[str(seed)] = {}
    addr = schedule(seed)
    g = np.empty(len(w), int)
    g[np.random.default_rng(seed + 70000).permutation(len(w)).reshape(-1, 6)] = (
        np.arange(6)
    )
    assert np.all((g[addr[:, :, 0, :, None]] + 1) % 6 == g[addr[:, :, 1, None, :]])
    for j, n in enumerate(TRAIN):
        a, ramp, quarter = inputs(w, n)
        stats = []
        for part in np.array_split(addr[:, j], 60):
            i, k = part.transpose(1, 0, 2)
            A = a[i].transpose(0, 2, 3, 1, 4)
            B = a[k].transpose(0, 2, 3, 4, 1)
            K = np.prod(A @ B, axis=2)
            T = norm(K)
            both = T.mean(1)
            upper = np.linalg.norm(both, axis=-1)
            perm = (T[:, 1] * np.roll(T[:, 1], 1, axis=-1)).sum(-1)
            corrs = []
            for f in [ramp, quarter]:
                s = norm(f[i][:, :, None] * f[k][:, None, :])
                corrs.append((s * T[:, 1]).sum(-1))
            stats.append(np.stack([upper, perm, *corrs], -1).reshape(-1, 4))
        flat = np.concatenate(stats)
        assert flat.shape == (96000, 4)
        d[n] = dict(
            zip(
                ["plain_upper", "rolled_order", "ramp_corr", "quarter_corr"],
                flat.mean(0).tolist(),
            )
        )
        print(seed, n, d[n], file=sys.stderr, flush=True)
    d["plain_floor"] = 1 - np.mean([d[n]["plain_upper"] for n in TRAIN])
    d["order_ramp_corr"] = np.mean([d[n]["ramp_corr"] for n in TRAIN])
    d["order_rolled_corr"] = np.mean([d[n]["rolled_order"] for n in TRAIN])
    d["paired_pool_size"] = 4002
    pairs = (
        addr[:, :, 0, :, None].astype(np.int32) * len(w) + addr[:, :, 1, None, :]
    ).ravel()
    d["distinct_pairs_across_spans"] = int(len(np.unique(pairs)))
    d["pairs_across_spans"] = len(pairs)
    d["mean_distinct_candidates_per_window"] = d["distinct_pairs_across_spans"] / len(w)
ids = triples(r)
results["read_triples"] = len(ids)
for n in TEST:
    a, ramp, quarter = inputs(r, n)
    q = np.log(r.price)
    chunks = [labels(q[b], n) for b in np.array_split(ids, 32)]
    y = np.concatenate([v["truth"][:, 1] for v in chunks])
    equal = np.concatenate([v["equal"] for v in chunks])
    net = np.concatenate([v["net"] for v in chunks])
    i, j, k = ids.T
    s = a[:, 1]
    formula = ((s[i] * s[j]).sum(-1)).prod(-1) - ((s[i] * s[k]).sum(-1)).prod(-1)
    scores = dict(
        net=net,
        formula=formula,
        ramp=ramp[i] * (ramp[j] - ramp[k]),
        quarter=quarter[i] * (quarter[j] - quarter[k]),
    )
    result = {}
    for label, mask in [
        ("all", y != 0),
        ("same", (y != 0) & equal),
        ("adverse", y * net < 0),
    ]:
        result[label] = dict(
            n=int(mask.sum()),
            **{
                key: float(((1 + np.sign(y * value))[mask] / 2).mean())
                for key, value in scores.items()
            },
        )
    results[str(n)] = result
    print(n, result, file=sys.stderr)
results["aggregate"] = {
    group: {key: np.mean([results[str(n)][group][key] for n in TEST]) for key in scores}
    for group in result
}
lr = np.array([rate(i) for i in range(TOTAL)])
results["lr_fraction_last_quarter"] = lr[2250:].sum() / lr.sum()
results["mirror"] = []
for n in TEST:
    base = np.array([0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1, 1, 1])
    delta = np.array([0, 0, 0, 0, 1, -3, 3, -1, 0, 0, 0, 0])
    z = np.repeat(np.stack([base + delta, base - delta]), n // 24, axis=1)
    t = np.linspace(-1, 1, n // 2)
    anti = z - z[:, ::-1]
    ramp = anti @ t / (np.linalg.norm(anti, axis=1) * np.linalg.norm(t))
    diff = np.diff(z, axis=-1)
    ii = np.argmax(z, axis=1)
    jj = np.argmin(z, axis=1)
    assert np.all(z[0, : n // 8] == z[1, : n // 8]) and np.all(
        z[0, -n // 8 :] == z[1, -n // 8 :]
    )
    assert (
        np.allclose(ramp[0], ramp[1], atol=1e-12, rtol=0)
        and (ii[0] - jj[0]) * (ii[1] - jj[1]) < 0
    )
    assert np.all(np.sort(abs(diff[0])) == np.sort(abs(diff[1])))
    double = np.concatenate(
        [z, np.repeat(base, n // 24)[None, :].repeat(2, 0) + 1], axis=-1
    )
    # Example has identical first-half order to candidate 1 and a different second half.
    example = double[0].copy()
    example[n // 2 :] = 1 + np.linspace(0, 1, n // 2)
    bars = np.stack([example, *double])[..., None] * 1e-4 + np.array(
        [0, 0.00001, -0.00001, 0]
    )
    bars = np.pad(bars, ((0, 0), (512 - n, 0), (0, 0)))
    # The mixed difference keeps this scalar slope feature exactly on order prompts.
    seq = torch.from_numpy(bars)
    variants = prompts(seq, n)
    combined = torch.cat([seq[:, None], variants], 1).flatten(0, 1)
    v = coordinates(combined, n)[:, 1].numpy()
    feature = (v @ (t / np.linalg.norm(t))).prod(-1).reshape(len(bars), 7)
    bow = (feature[:, 0] - feature[:, 1] - feature[:, 2] + feature[:, 3]) / 4
    order = (feature[:, 0] - feature[:, 4] - feature[:, 5] + feature[:, 6]) / 4
    np.testing.assert_allclose(bow, 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(order, feature[:, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(feature[1, 0], feature[2, 0], rtol=0, atol=1e-12)
    data = labels(bars[None], n)
    assert data["equal"].item() and data["truth"][0, 1] == 1
    assert np.allclose(data["dist"][0], 0, atol=1e-12)
    results["mirror"].append(
        dict(
            n=n,
            ramp=ramp.tolist(),
            strict_dist=data["dist"][0].tolist(),
            truth=int(data["truth"][0, 1]),
            order=np.sign(ii - jj).tolist(),
        )
    )
print(json.dumps(results, ensure_ascii=False, indent=2))
