"""Locked mechanism checks, no search across checkpoints."""

from pathlib import Path
import sys
import numpy as np
from base import read, save, ensure, ROOT, sha


def paired(a, b, counts):
    x, y = np.array(a), np.array(b)
    ensure(x.shape == y.shape == (1024,) and np.isfinite(x + y).all(), "panel")
    m = (counts @ (y - x)) / 1024
    return dict(
        advantage=float(y.mean() - x.mean()),
        fraction_saved=float(1 - x.mean() / y.mean()),
        low=float(np.quantile(m, 0.025)),
        high=float(np.quantile(m, 0.975)),
    )


def check(folder):
    out = {}
    rel = sha(ROOT / "release.json")
    r = np.random.default_rng(624922)
    # Resample blocks of four independent generator families, paired across models.
    counts = np.repeat(r.multinomial(256, [1 / 256] * 256, 4000), 4, axis=1).astype(
        "f8"
    )
    for seed in (873, 874):
        runs = {a: read(folder / f"{seed}-{a}.json") for a in "PIO"}
        for key in (
            "seed",
            "release",
            "init",
            "data",
            "weight",
            "parent",
            "parameters",
            "calibration",
        ):
            ensure(all(v[key] == runs["P"][key] for v in runs.values()), key)
        for a, row in runs.items():
            ensure(
                row["arm"] == a and row["seed"] == seed and row["release"] == rel,
                "version",
            )
            ensure(
                list(row["curve"]) == ["0", "128", "512", "1024", "1536", "2048"],
                "schedule",
            )
            ensure(row["curve"]["0"] == runs["P"]["curve"]["0"], "initial measures")
        s = {k: v["scores"] for k, v in runs.items()}
        p = s["P"]
        verify = {}
        for arm in ("O", "I"):
            item = s[arm]
            px = item["price"]
            old = p["price"]
            keep = all(
                px[a] <= 1.1 * old[a] for a in ("mae", "old", "recent", "wick", "p99")
            )
            keep = (
                keep
                and px["turn_recall"] >= old["turn_recall"] - 0.01
                and px["false_turn"] <= old["false_turn"] + 0.01
            )
            verify[arm] = dict(keep=keep, shift={a: px[a] - old[a] for a in old})
        contrasts = {}
        ok = True
        for other in "PO":

            def get(a, k="512-2"):
                return s[a]["transfer"][k]

            result = {
                k: paired(get("I")["per_" + k], get(other)["per_" + k], counts)
                for k in ("chart", "change")
            }
            result.update(
                direct=s["I"]["distance"]["refit"]
                < 0.9 * s[other]["distance"]["refit"],
                returning=get("I")["returning"] <= 1.05 * get(other)["returning"],
                small=get("I", "64-2")["mse"] <= 1.05 * get(other, "64-2")["mse"],
            )
            result["useful"] = (
                all(
                    result[k]["fraction_saved"] > 0.05 and result[k]["low"] > 0
                    for k in ("chart", "change")
                )
                and result["returning"]
                and result["small"]
            )
            contrasts[other] = result
            ok = ok and result["direct"] and result["useful"]
        out[str(seed)] = dict(
            protect=verify,
            versus=contrasts,
            all_checks=bool(ok and verify["I"]["keep"]),
        )
    return dict(
        release=rel,
        seeds=out,
        proceed_to_design_only=all(v["all_checks"] for v in out.values()),
    )


if __name__ == "__main__":
    save(Path(sys.argv[2]), check(Path(sys.argv[1])))
