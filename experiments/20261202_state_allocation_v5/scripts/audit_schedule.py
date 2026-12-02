"""Replay both seeds' complete input schedules without creating a neural model."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common import DESCRIPTION_POOLS, HORIZONS, QUOTAS, identity, json_file
from src.run import PROTOCOL, ready_data
from src.views import description, spans_for_mask


def audit(seed, corpus, stats):
    by_source = defaultdict(list)
    n_steps = PROTOCOL["study_defaults"]["updates"]
    for step in range(1, n_steps + 1):
        for task, count in enumerate(QUOTAS):
            for ordinal in range(count):
                h = (step - 1 + ordinal) % 3
                pool = DESCRIPTION_POOLS[h] if task == 2 else task
                groups, cdf = corpus.distribution(0, pool)
                rng = np.random.default_rng([seed, step, task, ordinal])
                source = groups[np.searchsorted(cdf, rng.random(), side="right")][0]
                by_source[source].append((step, task, ordinal, pool, h))
    # Order by physical file for IO only. Draw with the production sampler and
    # reset the per-example RNG exactly as in the training entry point.
    counts = np.zeros(3, int)
    desc_counts = np.zeros(3, int)
    trace = []
    for source, requests in sorted(by_source.items()):
        sh = corpus.shard(source)
        for step, task, ordinal, pool, h in requests:
            rng = np.random.default_rng([seed, step, task, ordinal])
            sid, row = corpus.draw(0, pool, rng)
            assert sid == source and sh.flags[row, 0] == 0 and sh.flags[row, pool + 1]
            assert np.isfinite(sh.bars[0]["v"][row, 3])
            hidden = []
            if task == 1:
                hidden = spans_for_mask(sh, row, rng).tolist()
                assert row - 255 <= hidden[0] and hidden[0] + 8 <= hidden[1] <= row - 8
                for a in hidden:
                    assert (
                        sh.time[a + 7] - sh.time[a] == 7
                        and sh.segment[a] == sh.segment[a + 7]
                    )
                    assert np.isfinite(sh.bars[0]["v"][a : a + 8, 3]).all()
            if task == 2:
                target = description(sh, row, stats)[h * 6 : h * 6 + 6]
                assert np.isfinite(target).all()
                desc_counts[h] += 1
            trace.append([step, task, ordinal, sid, row, *hidden])
            counts[task] += 1
    assert counts.tolist() == [n_steps * q for q in QUOTAS]
    return {
        "seed": seed,
        "steps": n_steps,
        "task_exposures": counts.tolist(),
        "description_exposures": dict(zip(map(str, HORIZONS), desc_counts.tolist())),
        "used_month_sources": len(by_source),
        "ordered_exposure_sha256": identity(sorted(trace)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    c, s = ready_data(args.cache)
    json_file(
        args.output,
        {
            "real_neural_executions": 0,
            "seeds": [audit(seed, c, s) for seed in PROTOCOL["seeds"]],
        },
    )
