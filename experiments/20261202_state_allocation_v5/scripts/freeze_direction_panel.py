"""Regenerate the exact pre-score development panel from verified prepared source bars."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.common import json_file, identity
from src.dataset import Corpus, snapshot, verify_cache
from src.metrics import direction
from src.panel import direction_labels


def build_panel(corpus, manifest):
    # All rare endpoints are eligible. Retain at most eight neutral candidates per
    # source/week by fixed random priority to bound memory before global balancing.
    seed = 291164
    pools = {c: defaultdict(list) for c in (-1, 0, 1)}
    population = Counter()
    for rec in sorted(manifest["files"], key=lambda r: r["id"]):
        sid = rec["id"]
        sh = corpus.shard(sid)
        ids = np.flatnonzero((sh.flags[:, 0] == 2) & (sh.flags[:, 5] > 0))
        if not len(ids):
            continue
        labels = direction_labels(sh, ids)
        weeks = (sh.trade_day[ids] + 3) // 7
        for week in np.unique(weeks):
            for c in (-1, 0, 1):
                choose = ids[(weeks == week) & (labels == c)]
                population[c] += len(choose)
                rng = np.random.default_rng([seed, sid, int(week), c + 1])
                if c == 0 and len(choose) > 8:
                    choose = rng.choice(choose, 8, replace=False)
                for end in choose:
                    pools[c][int(week)].append(
                        (
                            rng.random(),
                            rec["product"],
                            sid,
                            int(end),
                            int(sh.time[end - 64]),
                            int(sh.time[end]),
                        )
                    )
    records = {r["id"]: r for r in manifest["files"]}
    selected, used = [], defaultdict(list)
    for c in (-1, 1, 0):
        count = Counter()
        weeks = np.array(sorted(pools[c]))
        np.random.default_rng([seed, c + 1]).shuffle(weeks)
        while sum(count.values()) < 128:
            before = sum(count.values())
            for w in weeks:
                candidates = sorted(
                    pools[c][int(w)], key=lambda v: (count[v[1]], v[0], v[2], v[3])
                )
                for _, p, sid, end, a, b in candidates:
                    rec = records[sid]
                    occupied = used[rec["symbol"]]
                    if any(a <= right and b >= left for left, right in occupied):
                        continue
                    occupied.append((a, b))
                    if (
                        direction(
                            np.log(
                                corpus.shard(sid).bars[0]["v"][end - 64 : end + 1, 3]
                            )
                        )
                        != c
                    ):
                        raise ValueError("Scalar direction oracle disagrees")
                    selected.append(
                        {
                            "truth": c,
                            "week": int(w),
                            "source": sid,
                            "row": end,
                            "product": p,
                            "symbol": rec["symbol"],
                            "contract": rec["contract"],
                            "sha256": rec["sha256"],
                            "start_end_minutes_shanghai": [a, b],
                            "endpoint_shanghai": str(np.datetime64(b, "m")),
                        }
                    )
                    count[p] += 1
                    break
                if sum(count.values()) == 128:
                    break
            if sum(count.values()) == before:
                raise ValueError(f"Insufficient nonoverlapping cases for {c}")
    return {
        "split": "development",
        "seed": seed,
        "population": dict(sorted(population.items())),
        "rows": selected,
    }


def build_natural_panel(corpus, manifest):
    from src.common import ROOT, read_json

    protocol = read_json(ROOT / "configs/protocol.json")["comparison"][
        "natural_direction"
    ]
    population = read_json(ROOT / "configs/direction_panel.json")["population"]
    seen = Counter()
    selected = []
    picks = {}
    for c in (-1, 0, 1):
        rng = np.random.default_rng([protocol["seed"], c + 1])
        picks[c] = np.sort(
            rng.choice(population[str(c)], protocol["per_class"], replace=False)
        )
    for rec in sorted(manifest["files"], key=lambda r: r["id"]):
        sh = corpus.shard(rec["id"])
        ids = np.flatnonzero((sh.flags[:, 0] == 2) & (sh.flags[:, 5] > 0))
        if not len(ids):
            continue
        labels = direction_labels(sh, ids)
        for c, ranks in picks.items():
            eligible = ids[labels == c]
            lo, hi = np.searchsorted(ranks, [seen[c], seen[c] + len(eligible)])
            for end in eligible[ranks[lo:hi] - seen[c]]:
                selected.append(
                    {
                        "source": rec["id"],
                        "row": int(end),
                        "product": rec["product"],
                        "symbol": rec["symbol"],
                        "contract": rec["contract"],
                        "sha256": rec["sha256"],
                        "truth": c,
                        "week": (int(sh.trade_day[end]) + 3) // 7,
                        "start_end_minutes_shanghai": [
                            int(sh.time[end - 64]),
                            int(sh.time[end]),
                        ],
                    }
                )
            seen[c] += len(eligible)
    if any(seen[c] != population[str(c)] for c in picks):
        raise ValueError(
            "Direction population differs from the signed development snapshot"
        )
    return {
        "design": "stratified_uniform_minutes",
        "seed": protocol["seed"],
        "split": "development",
        "population": population,
        "rows": selected,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--natural", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = snapshot()
    verify_cache(args.cache, identity(manifest))
    builder = build_natural_panel if args.natural else build_panel
    json_file(args.output, builder(Corpus(args.cache), manifest))
