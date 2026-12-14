"""Same 64 completed bars, viewed from 17 real successive starts of one synthetic history."""

import torch
import numpy as np
from .signals import make, normalize, crop
from .judge import probe, hit, ci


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


def decision(results, cfg):
    g = cfg["gates"]
    out = {}
    for seed, group in results.items():
        cur = {}
        for arm in cfg["arms"]:
            arch, recipe = arm.split("_")
            a = group[arm]
            questions = cfg["questions"]
            v = a["offsets"]

            def avg(source, metric):
                return float(
                    np.mean([group[source]["offsets"][q][metric] for q in questions])
                )

            def comparison(control):
                old = avg(control, "mean_flip")
                acc = avg(arm, "mean_accuracy") - avg(control, "mean_accuracy")
                changes = {
                    q: {
                        m: ci(
                            v[q]["per_pair_" + m],
                            group[control]["offsets"][q]["per_pair_" + m],
                        )
                        for m in ("accuracy", "flip")
                    }
                    for q in questions
                }
                return dict(
                    accuracy_gain=acc,
                    flip_reduction=(1 - avg(arm, "mean_flip") / old)
                    if old > 0
                    else None,
                    retains=all(
                        c["accuracy"]["gain"] >= -g["retention"]
                        for c in changes.values()
                    ),
                    by_task=changes,
                )

            old = same_content(a["metrics"], cfg)
            fresh = all(
                v[q]["mean_accuracy"] >= g["query"]
                and v[q]["mean_flip"] <= g["stability"]
                for q in questions
            )
            grad = a["gradient"]
            cur[arm] = row = dict(
                legacy=old,
                fresh=fresh,
                average=avg(arm, "mean_accuracy"),
                flip=avg(arm, "mean_flip"),
                cosine={
                    k: all(
                        a["metrics"]["questions"][q]["mean"][k] > 0.60
                        for q in questions
                    )
                    for k in ["whole_cos", "query_cos"]
                },
            )
            if arch == "rolling":
                change = comparison("block_" + recipe)
                row["vs_block"] = change
                row["stable"] = (
                    change["retains"]
                    and change["flip_reduction"] is not None
                    and change["flip_reduction"] >= g["phase_drop"]
                )
            if recipe != "replay":

                def scores(name, q):
                    return group[name]["metrics"]["questions"][q]["pair_scores"][
                        "window_average"
                    ]

                delta = {
                    q: {
                        control: ci(scores(arm, q), scores(arch + "_" + control, q))
                        for control in ["initial", "replay"]
                    }
                    for q in questions
                }
                row["increments"] = delta
                row["worth_motion"] = (
                    sum(
                        d["initial"]["gain"] >= g["initial_gain"]
                        and d["replay"]["gain"] >= g["baseline_gain"]
                        for d in delta.values()
                    )
                    >= 2
                )
                names = grad["names"]
                row["ratio"] = float(
                    np.median(
                        [
                            t["norm"][names.index("travel")]
                            / max(1e-12, t["norm"][names.index("net")])
                            for t in a["audit"]
                        ]
                    )
                )
            if recipe == "balanced":
                effect = comparison(arch + "_fixed")
                row["vs_fixed"] = effect
                row["balanced_gain"] = (
                    g["ratio_floor"] <= row["ratio"] <= g["ratio_ceil"]
                    and effect["retains"]
                    and effect["accuracy_gain"] >= g["mean_gain"]
                )
            if arch == "rolling":
                row["advance"] = (
                    old["passed"]
                    and fresh
                    and row["stable"]
                    and row.get("worth_motion", True)
                    and row.get("balanced_gain", True)
                )
        out[seed] = cur

    def passed(a, k):
        return all(bool(v[a][k]) for v in out.values())

    return dict(
        by_seed=out,
        main_stability=passed("rolling_replay", "stable"),
        balance={
            q: passed(q + "_balanced", "balanced_gain") for q in ("block", "rolling")
        },
        candidates=[
            a for a in cfg["arms"] if a.startswith("rolling_") and passed(a, "advance")
        ],
    )
