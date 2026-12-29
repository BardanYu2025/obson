import json
import numpy as np
from checks import ROOT, seal, sha, ensure
from geometry import EVAL


def audit(seed):
    p = ROOT / "runs" / str(seed)
    s = json.loads((p / "results.json").read_text())
    ensure(
        s["release"] == seal() and s["scores"] == sha(p / "scores.npz"), "bad inputs"
    )
    v = np.load(p / "scores.npz")
    g = np.random.default_rng(seed + 896000)
    rows = {}
    for r in ["walk", "shock"]:
        p = s["prices"][r]
        a, b = p["original"], p["joint"]
        price = (
            b["relative"] < 1e-5
            and all(y <= 1.05 * x for x, y in zip(a["mae"], b["mae"], strict=True))
            and all(
                y >= max(0.95, x - 0.01)
                for x, y in zip(a["joint"], b["joint"], strict=True)
            )
            and b["recall"] >= a["recall"] - 0.01
            and b["false"] <= a["false"] + 0.01
        )

        def whole(arm):
            return float(np.mean([v[f"{r}_{n}_global_{arm}"].mean() for n in EVAL]))

        whole_ok = whole("joint") >= whole("native") - 0.02
        row = dict(
            price=price,
            global_native=whole("native"),
            global_joint=whole("joint"),
            global_ok=whole_ok,
        )
        for task in ["bow", "extrema"]:
            ref = [
                "native",
                "fixed",
                "ordered",
                "mismatch",
                "plain",
                "wrong_question",
                "cos_joint",
                "raw",
                "raw_joint",
                "formula",
                "net",
            ]
            names = ["joint"] + ref
            avg = []
            counts = []
            res = []
            for n in EVAL:
                z = np.stack([v[f"{r}_{n}_{task}_{k}"] for k in names], 1)
                valid = np.isfinite(z[:, 0])
                ensure((np.isfinite(z) == valid[:, None]).all(), "identical triples")
                z = z[valid]
                counts.append(len(z))
                avg.append(z.mean(0))
                idx = g.integers(len(z), size=(2048, len(z)))
                res.append(
                    np.concatenate([z[t].mean(1) for t in np.array_split(idx, 32)])
                )
            result = {
                k: x.tolist() for k, x in zip(names, np.stack(avg).T, strict=True)
            }
            draw = np.mean(res, axis=0)
            ci = np.quantile(draw[:, :1] - draw[:, 1:], [0.025, 0.975], axis=0).T
            bounds = dict(zip(ref, ci.tolist(), strict=True))

            def better(k):
                return bool(
                    np.mean(result["joint"]) - np.mean(result[k]) >= 0.02
                    and bounds[k][0] > 0
                )

            score = result["joint"]
            checks = dict(
                enough=min(counts) >= 2000,
                accuracy=bool(min(score) > 0.5 and np.mean(score) >= 0.55),
                gain=all(better(k) for k in ref[:7]),
            )
            row[task] = dict(
                n=counts,
                scores=result,
                ci=bounds,
                checks=checks,
                eligible=all(checks.values()) and price and whole_ok,
                extra=better("raw_joint"),
                vs_net=better("net"),
            )
        rows[r] = row
    return rows


if __name__ == "__main__":
    d = {str(seed): audit(seed) for seed in [1811, 1812]}
    d["eligibility"] = {
        t: all(r[t]["eligible"] for rows in d.values() for r in rows.values())
        for t in ["bow", "extrema"]
    }
    print(json.dumps(d, indent=2, allow_nan=False))
