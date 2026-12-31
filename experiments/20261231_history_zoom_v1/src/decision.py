"""Predeclared paired artificial checks. No tuning or mixing true and synthetic scores."""

from pathlib import Path
import sys
import numpy as np
from base import read, save, ROOT, sha, ensure


def keep(p, j):
    return (
        all(j[k] <= p[k] * 1.10 for k in ("mae", "old", "recent", "wick", "p99"))
        and j["recall"] >= p["recall"] - 0.01
        and j["false"] <= p["false"] + 0.01
    )


def check(root):
    digest = sha(ROOT / "release.json")
    for f, x in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == x, "release")
    market = read(root / "market.json")
    ensure(market["release"] == digest, "market")
    price = {}
    for cohort, item in market["panels"].items():
        for scope in ["all", "repeated"]:
            row = item["16"][scope]
            c = row.get("contrast", {})
            eligible = row.get("effective", 0) >= 12 and row["n"] >= 100
            room = (
                (
                    1
                    - max(
                        row["scores"][k]["gain"]
                        for k in ["range", "cross", "center", "move", "end"]
                    )
                )
                if eligible
                else 0.0
            )
            price[cohort + "_" + scope] = dict(
                eligible=eligible,
                room=room,
                signal=bool(
                    eligible
                    and room >= 0.05
                    and c["switch"]["mean"] >= 0.03
                    and c["switch"]["low"] > 0
                    and c["over_permutation"]["low"] > 0
                    and c["other_use"]["low"] > 0
                ),
            )
    controls = {}
    # Bootstrap synthetic charts as the indivisible unit, paired across all methods.
    for seed in [873, 874]:
        p, j = (read(root / f"{seed}-{k}.json") for k in "PJ")
        for data, arm in [(p, "P"), (j, "J")]:
            ensure(
                data["arm"] == arm
                and data["seed"] == seed
                and data["release"] == digest
                and data["parent"]
                == read(ROOT / "configs/parents.json")[str(seed)]["checkpoint"],
                "identity",
            )
            ensure(
                list(data["curve"]) == ["0", "128", "512", "1024", "1536", "2048"],
                "progress",
            )
        for k in ("init", "data", "weight", "cal", "parameters"):
            ensure(p[k] == j[k], k)
        ensure(p["curve"]["0"] == j["curve"]["0"], "initial scores")
        temp = {}
        for width in ["16", "8"]:
            a, b = (z["results"][width] for z in (p, j))
            for k in a["per_chart"]:
                if k not in ("net", "permuted"):
                    ensure(a["per_chart"][k] == b["per_chart"][k], k)
            r = {k: np.array(v) for k, v in b["per_chart"].items()}
            r["price_only"] = np.asarray(a["per_chart"]["net"])
            den = np.column_stack((r["best"][:, 0], r["best_return"][:, 1]))
            ensure(den.shape == (2048, 2) and den.sum(0).min() > 0, "panel")
            keys = [
                "price_only",
                "raw",
                "range",
                "cross",
                "center",
                "move",
                "end",
                "permuted",
            ]
            delta = np.stack([r["net"] - r[k] for k in keys], axis=1)
            dif = delta.sum(0) / den.sum(0)
            # Same 2048 held-out synthetic charts for both seeds; four families balanced per draw.
            weights = np.random.default_rng(98934).multinomial(
                512, np.full(512, 1 / 512), 4000
            )
            q = weights @ delta.reshape(512, 4, -1).sum(1)
            boot = (
                q.reshape(4000, len(keys), 2)
                / (weights @ den.reshape(512, 4, 2).sum(1))[:, None, :]
            )
            ensure(np.isfinite(boot).all(), "bootstrap")
            low, high = np.quantile(boot, [0.025, 0.975], axis=0)
            metrics = {
                k: dict(d=dif[i].tolist(), lo=low[i].tolist(), hi=high[i].tolist())
                for i, k in enumerate(keys)
            }
            temp[width] = dict(
                contrasts=metrics,
                safe=keep(a["price"], b["price"]),
                order_test=bool(low[-1, 0] > 0),
                benefit=bool(min(dif[:-1, 0]) > 0.02 and min(low[:-1, 0]) > 0),
                extension=bool(
                    min(dif[:2, 1]) >= -0.02
                    and b["test"]["scores"]["net"]["swap_back"] > 0
                ),
                swap=bool(b["test"]["scores"]["net"]["swap"] > 0.03),
            )
        one, two = temp["16"], temp["8"]
        controls[seed] = dict(
            widths=temp,
            passed=bool(
                one["safe"]
                and two["safe"]
                and one["swap"]
                and one["benefit"]
                and one["extension"]
                and one["order_test"]
                and two["contrasts"]["price_only"]["d"][0] >= 0
                and two["swap"]
            ),
        )
    return dict(
        release=digest,
        real_price_only=price,
        synthetic=controls,
        candidate=all(x["signal"] for x in price.values())
        and all(x["passed"] for x in controls.values()),
    )


if __name__ == "__main__":
    save(Path(sys.argv[2]), check(Path(sys.argv[1])))
