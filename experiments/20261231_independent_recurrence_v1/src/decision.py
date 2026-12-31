import sys
import numpy as np
from pathlib import Path
from base import sha, ensure, read, ROOT, save


def delta(a, b):
    x = np.array(a["by_set"]) - np.array(b["by_set"])
    ensure(x.shape == (512,) and np.isfinite(x).all(), "paired")
    idx = np.random.default_rng(227).integers(len(x), size=(4000, len(x)))
    return dict(
        mean=float(x.mean()),
        lower=float(np.quantile(x[idx].mean(1), 0.025)),
        headroom=1 - b["avg"],
    )


def compare(folder):
    market = read(folder / "market.json")
    release = sha(ROOT / "release.json")
    ensure(market["release"] == release, "different market")
    panels = [
        market["panels"][p][k] for p in ("later", "other") for k in ("all", "repeated")
    ]

    def support(a):
        return (
            a["n"] >= 60
            and a["effective"] >= 12
            and a["mean"]["path"] > a["mean"]["net"]
            and a["mean"]["path"] > 0.4
        )

    # Calibration only. These panels have neither learned representations nor forecasts.
    natural = all(support(a) for a in panels) and all(
        a["lower"]["path"] > 0 for a in panels[:2]
    )
    data = set()
    res = []
    for seed in (873, 874):
        arms = {k: read(folder / f"{seed}-{k}.json") for k in "BLSR"}
        for k, v in arms.items():
            ensure(
                v["arm"] == k
                and v["seed"] == seed
                and v["release"] == release
                and v["parent"]
                == read(ROOT / "configs/parents.json")[str(seed)]["checkpoint"],
                "identity",
            )
            data.add(v["data"])
            ensure(list(v["curve"]) == ["0", "128", "512", "1024", "1536"], "steps")
        ensure(len({arms[k]["init"] for k in "BLS"}) == 1, "unequal starts")
        checks = {}
        gaps = {}
        b = arms["B"]
        checks["price"] = all(
            m["protection"]["max_vector"] < 1e-4
            and m["protection"]["max_ohlc"] < 1e-4
            and m["protection"]["max_angle_error"] < 1e-10
            for m in b["curve"].values()
        )
        for q in ["source", "order", "level"]:
            e = b["evaluation"][q]
            t = e["final"]
            controls = {
                k: v["evaluation"][q]["final"] for k, v in arms.items() if k != "B"
            }
            controls.update({k: v for k, v in e.items() if k != "final"})
            for v in arms.values():
                ensure(
                    all(
                        v["evaluation"][q][k] == e[k]
                        for k in ["price", "path", "increments", "net"]
                    ),
                    "controls",
                )
            gaps[q] = {k: delta(t, v) for k, v in controls.items()}
            checks[q] = t["avg"] >= (0.6 if q == "source" else 0.4) and all(
                gaps[q][k]["mean"] > 0.03 and gaps[q][k]["lower"] > 0
                for k in ("L", "S", "white", "parent")
            )
            if q != "source":
                checks[q] = checks[q] and min(t["parallel"], t["opposite"]) > 0.36
                checks[q + "_vs_price"] = all(
                    gaps[q][k]["mean"] >= 0
                    for k in ["price", "increments", "net", "path", "R"]
                )
        res.append(dict(seed=seed, checks=checks, gaps=gaps))
    ensure(len(data) == 1, "data mismatch")
    return dict(
        release=release,
        natural=bool(natural),
        arms=res,
        source_data=list(data)[0],
        transfer_gate=bool(natural and all(all(v["checks"].values()) for v in res)),
        real_execution=False,
    )


if __name__ == "__main__":
    save(Path(sys.argv[2]), compare(Path(sys.argv[1])))
