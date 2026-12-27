"""Mother-level scoring after independent prediction. No calibration or fitting here."""

import numpy as np
from .identity import CFG
from .trials import ALL, READS, CONTROLS, load_npz, count4, archive


def compare(hits, blocks):
    # One row per mother. All columns share the resampled time blocks.
    n = len(blocks)
    if not n:
        return dict(n=0, blocks=0, effective=0.0, rates={}, difference={})
    names = list(hits)
    y = np.column_stack(list(hits.values())).astype(float)
    assert len(y) == n and np.isin(y, [0, 1]).all()
    _, i, c = np.unique(blocks, return_inverse=True, return_counts=True)
    sums = np.zeros((len(c), len(names)))
    np.add.at(sums, i, y)
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    draws = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=CFG["draws"])
    rates = y.mean(0)
    resampled = (draws @ sums) / (draws @ c)[:, None]
    diff = {}
    for key in ("unpack", "before", "layer3", "layer6"):
        k = names.index(key)
        diff[key] = {
            name: dict(
                delta=float(rates[k] - rates[j]),
                ci=np.quantile(
                    resampled[:, k] - resampled[:, j], [0.025, 0.975]
                ).tolist(),
            )
            for j, name in enumerate(names)
            if j != k
        }
    return dict(
        n=n,
        blocks=len(c),
        effective=float(n * n / (c @ c)),
        rates=dict(zip(names, rates.tolist())),
        difference=diff,
    )


def local(out, ref):
    truth = out["oracle"]
    blocks = ref["blocks"][ref["mothers"]]
    counts = {k: count4(truth, v) for k, v in out.items()}
    ok = {k: (truth == v).all((1, 2)) for k, v in out.items()}

    def subset(mask):
        return dict(
            n=int(mask.sum()), correct={k: int(x[mask].sum()) for k, x in ok.items()}
        )

    parts = {str(t): subset(ref["pins"][:, i]) for i, t in enumerate(CFG["targets"])}
    parts["gap_le_1_bp"] = subset(ref["gap"] <= 1)
    parts["gap_gt_1_bp"] = subset(ref["gap"] > 1)
    return dict(counts=counts, strict=compare(ok, blocks), slices=parts)


def background(cross, blocks):
    report = {}
    for i, n in enumerate(CFG["context"]):
        for j, f in enumerate(("high", "low")):
            truth = cross["oracle"][:, i, :, :, j]
            close = cross["close"][:, i, :, :, j]
            mask = (truth != 0).all((1, 2)) & (abs(truth.sum((1, 2))) == 2)
            pairs = truth[:, 1, 0] * truth[:, 1, 1] < 0
            hard = pairs & (close[:, 1, 0] * close[:, 1, 1] >= 0)
            hit = {k: v[:, i, :, :, j] == truth for k, v in cross.items()}

            def count(ids):
                return dict(
                    n=int(ids.sum()),
                    correct={k: int(v[ids, 1, :].all(1).sum()) for k, v in hit.items()},
                )

            grid = compare(
                {k: v[mask].all((1, 2)) for k, v in hit.items()}, blocks[mask]
            )
            report[f"{n}_{f}"] = dict(
                grid=grid,
                pairs=count(pairs),
                hard=count(hard),
                one_true=int((mask & (truth.sum((1, 2)) < 0)).sum()),
            )
    return report


def enough(s):
    return s["effective"] >= CFG["effective"]


def local_judgment(r, ready):
    s = r["strict"]
    if not ready or not enough(s) or s["rates"]["raw"] < CFG["raw_floor"]:
        return "unqualified"
    a = s["rates"]
    gap = s["difference"]["unpack"]

    def above(k):
        return gap[k]["ci"][0] > 0

    if (
        a["unpack"] >= CFG["strict_floor"]
        and above("initial")
        and above("wrong")
        and gap["decoded"]["ci"][0] >= -CFG["margin"]
    ):
        return "accessible"
    if a["decoded"] >= CFG["strict_floor"] and gap["decoded"]["ci"][1] < -CFG["margin"]:
        if (
            a["before"] >= CFG["strict_floor"]
            and gap["before"]["ci"][1] < -CFG["margin"]
        ):
            return "after_write_limited"
        if (
            a["before"] < CFG["strict_floor"]
            and s["difference"]["before"]["decoded"]["ci"][1] < -CFG["margin"]
        ):
            return "both_limited"
    return "uncertain"


def context_judgment(r, ready):
    s = r["grid"]
    if (
        not ready
        or s["n"] < CFG["grids"]
        or not enough(s)
        or r["hard"]["n"] < CFG["hard"]
    ):
        return "unqualified"
    g = s["difference"]["unpack"]
    if (
        all(g[k]["ci"][0] > 0 for k in ("close", "body", "wrong", "initial"))
        and g["decoded"]["ci"][0] >= -CFG["margin"]
    ):
        return "supported"
    return "not_established"


def assess(folder, shared, arm, fit):
    ref = load_npz(shared / "references.npz")
    cases = [
        load_npz(arm / ("native" if j == 0 else f"swap{j}") / "predictions.npz")
        for j in range(4)
    ]
    for v in cases:
        np.testing.assert_array_equal(v["mothers"], ref["mothers"])
    base = cases[0]["meta"]
    if base.shape != (len(ref["mothers"]), 3):
        raise ValueError("metadata shape")
    for case in cases[1:]:
        np.testing.assert_array_equal(case["meta"][:, :2], base[:, :2])
        # Permuting two terms leaves the exact mean range invariant; finite
        # precision summation before FP32 storage can shift the rounded scale.
        np.testing.assert_allclose(case["meta"][:, 2], base[:, 2], rtol=2e-7, atol=0)
    shifts = [int(np.sum(v["meta"][:, 2] != base[:, 2])) for v in cases[1:]]
    out = {k: ref[k] for k in CONTROLS}
    out.update({k: np.stack([v[k] for v in cases], axis=1) for k in READS})
    g = {k: (ref if k in CONTROLS else cases[0])["grid_" + k] for k in ALL}
    assert all(
        v.shape == (len(ref["mothers"]), 4, 2) and np.isin(v, [-1, 0, 1]).all()
        for v in out.values()
    )
    assert all(
        v.shape == (len(ref["ids"]), 3, 2, 2, 2) and np.isin(v, [-1, 0, 1]).all()
        for v in g.values()
    )
    loc = local(out, ref)
    bg = background(g, ref["blocks"])
    ready = all(v["converged"] for v in fit["fits"].values())
    status = local_judgment(loc, ready)
    extra = {k: context_judgment(bg[k], ready) for k in ("8_high", "8_low")}
    # Only after all four passes. Keep per-mother outcomes for independent audit.
    archive(
        folder / "hits.npz",
        **{k: (v == out["oracle"]).all((1, 2)) for k, v in out.items()},
        blocks=ref["blocks"][ref["mothers"]],
    )
    return dict(
        local=loc,
        context=bg,
        status=status,
        background=extra,
        converged=ready,
        scale_rounding_shifts=shifts,
    )


def decide(results):
    if set(results) != set(CFG["arms"]):
        raise ValueError("three models required")
    primary = [results[k] for k in CFG["primary"]]
    votes = [r["status"] for r in primary]
    local_result = votes[0] if votes[0] == votes[1] else "inconclusive"
    if "unqualified" in votes:
        local_result = "unqualified"
    contexts = [r["background"][k] for r in primary for k in ("8_high", "8_low")]
    joint = (
        "unqualified"
        if "unqualified" in contexts
        else ("supported" if set(contexts) == {"supported"} else "not_established")
    )
    return dict(
        local=local_result,
        context=joint,
        primary=CFG["primary"],
        both_supported=(local_result == "accessible" and joint == "supported"),
        sensitivity_only="873-B",
        promotion=False,
        holdout_open=False,
    )
