"""Only terminal decisions. Parent-paired resampling conditions on generated paths."""

import json
import hashlib
from collections import defaultdict
import numpy as np
from .market import C
from .identity import CFG, ROOT, seal
from .execute import read
from .score import FIELDS, summarize
from .policy import schedule


def criteria(clean, weak, noise, w, skill, w0, ci, margin):
    # [arm, metric]. D is primary. No arm can compensate for a failed primary.
    gap = float(weak["fixed"][-1, 2] - clean["fixed"][-1, 2])
    gain = float(weak["fixed"][-1, 2] - weak[skill][-1, 2])
    results = {
        "induced": gap >= 0.01,
        "rescue": gain >= max(0.01, 0.25 * gap) and ci[0] > 0,
        "timing": margin > 0,
        "learned": clean["fixed"][-1, 3] <= 0.10,
        "converge": clean[skill][-1, 3] <= clean["fixed"][-1, 3] + 0.02
        and np.mean(w["clean"][-2:, 0]) <= 1.1 * w0[0],
        "noise": np.max(w["noise"][2:, 2]) <= 1.10 * w0[2]
        and noise[skill][-1, 4] <= noise["fixed"][-1, 4] + 0.02,
        "price": all(
            d[skill][-1, 3] <= d["fixed"][-1, 3] + 0.02 for d in [clean, weak, noise]
        ),
        "transfer": all(
            (d[skill][-1, 5:] - d["fixed"][-1, 5:]).min() >= -0.03
            for d in [clean, weak, noise]
        ),
        "other_arms": np.mean(weak["fixed"][:-1, 2] - weak[skill][:-1, 2]) >= 0,
    }
    return dict(
        gap=gap,
        gain=gain,
        interval=ci,
        time_gain=margin,
        checks={k: bool(v) for k, v in results.items()},
        go=bool(all(results.values())),
    )


def main():
    seal()
    root = ROOT / "runs/screen"
    w0 = read(root / "base.json")["decision"]["weights"]
    rng = np.random.default_rng(46531)
    n = C["test_pairs"]
    res = rng.multinomial(n, np.full(n, 1 / n), size=C["bootstrap"]).astype("f8")
    results = {}
    seconds = 0.0
    for seed in C["seeds"]:
        init = set()
        early = set()
        scores = defaultdict(dict)
        draws = {}
        allw = defaultdict(dict)
        for scene in C["scenes"]:
            ref = read(root / (scene + ".json"))
            plan = schedule(ref["reference"], w0)
            assert plan == ref["weights"]
            for method in C["policies"]:
                f = root / f"{scene}-{method}-{seed}"
                t = read(f.with_suffix(".json"))
                init.add(t["initial"])
                assert t["tape"] == ref["signature"] and t["weights"] == plan[method]
                seconds += t["seconds"]
                for suf, h in t["files"].items():
                    assert (
                        hashlib.sha256(f.with_suffix(suf).read_bytes()).hexdigest() == h
                    )
                with np.load(f.with_suffix(".npz"), allow_pickle=False) as z:
                    v = z["scores"]
                    assert v.shape == (C["epochs"], 4, n, 28)
                    assert np.isfinite(v).all()
                    assert np.array_equal(summarize(v.sum(-2)), t["scores"])
                    assert z["loss"].shape == (C["epochs"] * C["interval"], 4, 5)
                    assert np.isfinite(z["loss"]).all()
                    for i, flags in enumerate(CFG["arms"].values()):
                        for j, flag in enumerate(flags):
                            if not flag:
                                assert not z["gradient"][:, i, j + 14].any()
                    if scene == "noise":
                        assert np.min(summarize(v.sum(-2))[..., 4]) >= 1 - 1e-6
                    scores[scene][method] = summarize(v[-1].sum(1))
                    if scene == "weak":
                        draws[method] = res @ v[-1, -1, :, :8].astype("f8")
                if "mean" not in method:
                    early.add(json.dumps(t["epochs"][0], sort_keys=True))
                allw[method][scene] = np.array(t["weights"])
            for key, mean in (("skill", "mean"), ("pace", "pace_mean")):
                assert np.allclose(allw[key][scene].mean(0), allw[mean][scene].mean(0))
        assert len(init) == len(early) == 1
        verdict = {}

        def err(x):
            return 0.5 * (x[:, 0] / x[:, 1] + x[:, 2] / x[:, 3])

        for method, mean in (("skill", "mean"), ("pace", "pace_mean")):
            ci = np.quantile(
                err(draws["fixed"]) - err(draws[method]), [0.005, 0.995]
            ).tolist()
            margin = float(scores["weak"][mean][-1, 2] - scores["weak"][method][-1, 2])
            verdict[method] = criteria(
                scores["clean"],
                scores["weak"],
                scores["noise"],
                allw[method],
                method,
                w0,
                ci,
                margin,
            )
        results[str(seed)] = dict(
            verdict=verdict,
            initial=init.pop(),
            terminal={
                k: {m: a.tolist() for m, a in v.items()} for k, v in scores.items()
            },
        )
    assert len({r["initial"] for r in results.values()}) == 2
    selected = [
        m
        for m in ["skill", "pace"]
        if all(r["verdict"][m]["go"] for r in results.values())
    ]
    print(
        json.dumps(
            dict(
                fields=FIELDS,
                base=w0,
                elapsed_training_sum=seconds,
                results=results,
                candidates=selected,
                decision=selected[0] if selected else "retain_fixed",
                synthetic_only=True,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
