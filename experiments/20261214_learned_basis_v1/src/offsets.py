"""Same 64 completed bars, viewed from 17 real successive starts of one synthetic history."""

import torch
import numpy as np
from .signals import make, normalize, crop
from .judge import probe, hit


@torch.no_grad()
def across_windows(net, cfg):
    read, _, _ = probe(net, cfg)
    n = cfg["phase_pairs"]
    results = {}
    for j, key in enumerate(cfg["questions"] + ["walk"]):
        if key == "walk":
            raw, _ = make(cfg["walk_stream"], 1, 3 * n, blocks=34)
            x = raw[:n]
            start = torch.from_numpy(
                np.random.default_rng(cfg["walk_stream"]).integers(17, 433, n)
            )
        else:
            raw, a, _ = make(cfg["phase_stream"], j, n, key, blocks=34)
            x = raw[:, :, 0].flatten(0, 1)
            start = a.repeat_interleave(2)
        truth = normalize(crop(x, start))[0][:, :, 3]
        target = truth.reshape(n, 2, 64) if key != "walk" else None
        if start.min() < 16 or start.max() > 448:
            raise ValueError("Address outside mutual support")
        scores = []
        labels = []
        diff = []
        error = []
        for k in range(cfg["phase_max"] + 1):
            data = x[:, k : k + 512]
            idx = start - k
            if not torch.equal(crop(data, idx), crop(x, start)):
                raise ValueError("Different child")
            q = net.query(net.enc(normalize(data)[0]), idx)[0]
            y = read(q)
            if k == 0:
                y0 = y
            diff.append((y - y0).abs().mean().item())
            error.append((y - truth).abs().mean().item())
            if key == "walk":
                continue
            y = y.reshape(n, 2, 64)
            left = (y - target[:, :1]).square().mean(-1)
            right = (y - target[:, 1:]).square().mean(-1)
            # 1 = vote for the first member, .5 = tie. Both rows see the same two options.
            lab = hit(right - left)
            labels.append(lab)
            scores.append((lab[:, 0] + 1 - lab[:, 1]) * 0.5)
        row = dict(path_shift=diff, mae=error)
        if labels:
            labs = torch.stack(labels)
            score = torch.stack(scores)
            switches = (labs[1:] - labs[:-1]).abs().mean(-1)
            row.update(
                accuracy=score.mean(1).tolist(),
                adjacent=switches.mean(1).tolist(),
                relative_to_first=(labs - labs[0]).abs().mean((1, 2)).tolist(),
                per_pair_accuracy=score[:8].mean(0).tolist(),
                per_pair_flip=switches[:8].mean(0).tolist(),
                mean_accuracy=score[:8].mean().item(),
                mean_flip=switches[:8].mean().item(),
                minimum=score[:8].mean(1).min().item(),
            )
        results[key] = row
    return results


def same_content(metrics, cfg):
    g = cfg["gates"]
    rank = all(
        v["rank"] >= g["rank"] and v["sd"] >= g["scatter"]
        for v in metrics["diversity"].values()
    )
    per = {}
    for k, t in metrics["questions"].items():
        a = t["mean"]
        per[k] = dict(
            direct=a["direct"] >= g["direct"],
            read=min(a["query"], a["shift"]) >= g["query"],
            control=a["window_average"] - max(a["wrong"], a["shuffled"])
            >= g["control_gap"],
            nuisance=a["window_average"] - a["marker_average"] <= g["wick_drop"],
            location=t["top1"] >= g["location"],
        )
    return dict(
        rank=rank,
        by_question=per,
        passed=rank and all(all(v.values()) for v in per.values()),
    )
