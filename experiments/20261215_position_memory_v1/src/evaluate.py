"""End step only. Every comparison uses exactly the same historical triplets."""

import numpy as np
import torch
from . import reference as ref
from .data import windows
from .identity import CFG, SOURCE, atomic, save
from .model import prepare_features
from .panel import BASES, BANDS
from .train import ARMS


@torch.no_grad()
def predict(bars, idx, models, device):
    features = prepare_features(torch.tensor(windows(bars, idx), device=device, dtype=torch.float32))
    out = [{}, {}]
    for key, (m, position) in models.items():
        z = m.write(features, position)
        if z.numel() * z.element_size() != 512 * len(idx) or not torch.isfinite(z).all():
            raise ValueError("Invalid code")
        for group, (s, e) in zip(out, ref.ADDR, strict=True):
            for mode in [True, False] if key != "zero" else [True]:
                y, log = m.query(z, s, e, 7, 13, edge=mode)
                arr = torch.cat([y, log], 1).cpu().double().numpy()
                if not np.isfinite(arr).all():
                    raise ValueError("Prediction")
                group[key if mode else key + "_projection"] = np.column_stack(
                    [ref.classify(arr[:, :2]), np.expm1(arr[:, 2:])]
                )
    return out


def bootstrap(query, q, b, pairs):
    blocks, ix = np.unique([x[1] for x in query], return_inverse=True)
    n = len(blocks)
    draws = np.random.default_rng(CFG["bootstrap"]).multinomial(n, [1 / n] * n, size=CFG["draws"])

    def dist(index, y):
        sums = ref.mean_by_block(y, index, n)
        count = draws @ np.bincount(index, minlength=n)
        if not (count > 0).all():
            raise ValueError("Empty main bootstrap draw")
        return (draws @ sums) / count

    rates, errors = {}, {}
    for k in q:
        rates[k] = dist(ix[pairs[:, 0]], ref.correctness(q[k], b[k], pairs).mean(1))
        errors[k] = dist(ix, np.abs(q[k][:, 2:] - q["raw"][:, 2:]).mean(1))

    def delta(a, b, c):
        order = rates[a] - rates[b]
        amp = errors[c] - errors[a]
        return dict(
            order=np.quantile(order, [0.025, 0.975]).tolist(),
            mae=np.quantile(amp, [0.025, 0.975]).tolist(),
            references=[b, c],
        )

    return delta


def bounds():
    def best(name):
        fixed = SOURCE["panels"]["1"][name]["methods"]
        refs = [fixed[k] for k in BASES if k != "analytic"] + [SOURCE["analytic"][name]]
        return {
            k: op(r[k] for r in refs)
            for k, op in [
                ("retrieval", max),
                ("mae", min),
                ("same", max),
                ("flip", max),
                ("amplitude_p90", min),
            ]
        }

    return {k: best(k) for k in BANDS}


def judge(recent, middle, delta):
    refs = bounds()
    r = refs["recent"]
    m = refs["middle"]
    if (
        r["retrieval"] != SOURCE["panels"]["1"]["recent"]["methods"]["bar"]["retrieval"]
        or r["mae"] != SOURCE["panels"]["1"]["recent"]["methods"]["four"]["mae"]
    ):
        raise ValueError("Unexpected reference")
    result = {}
    for seed in CFG["seeds"]:
        keys = [f"{name}-{seed}" for name in ARMS]
        checks = {}
        for k in keys:
            a, h = recent[k], middle[k]
            ci = delta(k, "bar", "four")
            loss = 1 + CFG["guard_mae"]
            tests = dict(
                order=a["retrieval"] >= r["retrieval"] + CFG["retrieval_gain"],
                amplitude=a["mae"] <= r["mae"] * (1 - CFG["mae_gain"]),
                order_positive=ci["order"][0] > 0,
                mae_positive=ci["mae"][0] > 0,
                same=a["same"] >= r["same"] - CFG["side_margin"],
                flip=a["flip"] >= r["flip"] - CFG["side_margin"],
                p90=a["amplitude_p90"] <= r["amplitude_p90"] * loss,
                middle_order=h["retrieval"] >= m["retrieval"] - CFG["side_margin"],
                middle_mae=h["mae"] <= m["mae"] * loss,
                middle_p90=h["amplitude_p90"] <= m["amplitude_p90"] * loss,
            )
            checks[k] = dict(
                passed=all(tests.values()), tests=tests, paired95=ci, vs_zero=delta(k, "zero", "zero")
            )
        left, right = keys
        a, c = recent[right], recent[left]
        gain = a["retrieval"] - c["retrieval"]
        ci = delta(right, left, left)
        order = (
            gain >= CFG["position_gain"]
            and ci["order"][0] > 0
            and a["mae"] <= c["mae"] * (1 + CFG["guard_mae"])
        )
        amp = (
            a["mae"] <= c["mae"] * (1 - CFG["mae_gain"])
            and ci["mae"][0] > 0
            and gain >= -CFG["noninferiority"]
        )
        result[str(seed)] = dict(
            absolute=checks,
            order=order,
            amplitude=amp,
            paired95=ci,
            vs_wrong_question={
                k: {
                    w: delta(k, k + "_wrong_" + w, k + "_wrong_" + w)
                    for w in ("field", "band", "state")
                }
                for k in keys
            },
            same_weights_gate95=delta(right, right + "_no_child", right + "_no_child"),
            fixed_projection95=delta(right + "_projection", left + "_projection", left + "_projection"),
            control=checks[left]["passed"],
            position=checks[right]["passed"],
        )
    flags = {
        k: all(v[k] for v in result.values()) for k in ("control", "position", "order", "amplitude")
    }
    if flags["position"] and (flags["order"] or flags["amplitude"]):
        action = "position"
    elif flags["control"]:
        action = "retain-control"
    elif not any(v["control"] or v["position"] for v in result.values()):
        action = "stop-recipe"
    else:
        action = "insufficient"
    return dict(
        decision=action,
        scope="one-minute development only",
        bounds=refs,
        seeds=result,
        replicated=flags,
    )


def evaluate(panels, bars, models, device, folder):
    metrics = {}
    for period, (bank, queries, groups) in panels.items():
        save(folder / f"addresses-{period}.json", dict(bank=bank, queries=queries))
        ids = [x[2] for x in bank + queries]
        batch = CFG["eval_batch"]
        preds = [predict(bars, ids[i : i + batch], models, device) for i in range(0, len(ids), batch)]
        block = {}
        for j, name in enumerate(BANDS):
            base_b, base_q, items, expect = groups[name]
            b, q = dict(base_b), dict(base_q)
            for key in preds[0][j]:
                v = np.concatenate([x[j][key] for x in preds])
                b[key], q[key] = v[: len(bank)], v[len(bank) :]
            # Counterfactual answers. Keep each query's candidate list and truth fixed.
            for k in models:
                if k.startswith(("position-", "control-")) and "_" not in k:
                    q[k + "_wrong_state"] = np.roll(q[k], len(queries) // 2, axis=0)
                    b[k + "_wrong_state"] = b[k]
                    q[k + "_wrong_band"] = np.concatenate([x[1 - j][k] for x in preds])[len(bank) :]
                    b[k + "_wrong_band"] = b[k]
                    q[k + "_wrong_field"] = q[k][:, [1, 0, 3, 2]]
                    b[k + "_wrong_field"] = b[k]
            table = ref.score(bank, queries, b, q)
            table.pop("room")
            if table["pair_digest"] != expect["pair_digest"]:
                raise ValueError("Changed evaluation pairing")
            block[name] = table
            with atomic(folder / f"{period}-{name}.npz") as temp, temp.open("wb") as f:
                np.savez_compressed(
                    f,
                    pairs=items,
                    **{"q_" + k: x for k, x in q.items()},
                    **{"b_" + k: x for k, x in b.items()},
                )
            if period == 1 and name == "recent":
                if not table["supported"]:
                    raise ValueError("Insufficient scope")
                delta = bootstrap(queries, q, b, items)
        metrics[str(period)] = block
    save(folder / "metrics.json", metrics)
    result = judge(*(metrics["1"][k]["methods"] for k in BANDS), delta)
    save(folder / "decision.json", result)
    return result
