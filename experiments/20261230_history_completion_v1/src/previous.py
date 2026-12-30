"""Read only archived aggregate comparisons, no future series or fitted objects."""

from screen import ROOT, sha, check
import json
import sys
from pathlib import Path


def previous(path):
    meta = json.loads((ROOT / "experiment.json").read_text())
    identity = meta["predecessor"]["archived_forecast"]["sha256"]
    check(sha(path) == identity)
    original = json.loads(path.read_text())
    results = []
    for task in ("direction_1", "close_1", "volatility_15"):
        for method in ("cosine", "linear", "mlp"):
            for suffix in ("", "_scale"):
                target = method + "_content" + suffix
                rows = {}
                for seed in ("873-A", "874-A"):
                    a = original[seed][task]
                    checks = a["checks"][target]["against"]
                    rows[seed] = dict(
                        estimate=a["mean_error"][target],
                        others={k: a["mean_error"][k] for k in checks},
                        lower={k: v["lower"] for k, v in checks.items()},
                    )

                def both(names):
                    return all(
                        r["lower"][k] > 1e-12 for r in rows.values() for k in names
                    )

                raw = method + "_raw" + suffix
                init = method + "_initial" + suffix
                results.append(
                    dict(
                        task=task,
                        method=target,
                        comparison=rows,
                        pair_raw=both([raw]),
                        pair_raw_and_init=both([raw, init]),
                        original_all=both(checks.keys()),
                    )
                )
    return dict(
        source=identity,
        previous_only=True,
        post_hoc_subsets=True,
        counts={
            k: sum(r[k] for r in results)
            for k in ("pair_raw", "pair_raw_and_init", "original_all")
        },
        records=results,
    )


if __name__ == "__main__":
    print(json.dumps(previous(Path(sys.argv[1])), indent=2))
