"""Independent eligibility check. Calendar arithmetic only; no model execution."""

import sys
from pathlib import Path
import json
import numpy as np
from src import ladder, horizon, budget
from src.identity import read, check, ROOT, SOURCE, sha
from src.tape import Panel


def audit(d, t):
    for k, v in read(ROOT / "configs/tape.json")["files"].items():
        check(d / k, v)
    if sha(t) != SOURCE["table_sha"]:
        raise ValueError("tick table")
    p = Panel(d, read(t))
    old = horizon.qualify(p)
    spec = ladder.qualify(p)
    proof = budget.support(p.bank)
    if proof != budget.SPEC["expected"]:
        raise ValueError("matched library")
    y = ladder.labels(p)
    independent = {}
    for h in horizon.H:
        for step, size in ((512, "medium"), (64, "large")):
            ids = []
            for _, _, k, s, a, n in read(d / "runs.json"):
                if k != 1 or s != "train" or n < 512 + h:
                    continue
                minutes = p.tape[a : a + n, 0]
                if (np.diff(minutes) <= 0).any():
                    raise ValueError("non-increasing clock")
                end = np.arange(511, n - h, step)
                use = minutes[end + h] - minutes[end] == h
                ids.extend((end[use] - 511 + a).tolist())
            index = p.bank.fit[size][h]
            np.testing.assert_array_equal(p.bank.ids[index], ids)
            final = np.array(ids) + 511
            c = p.tape[final, 4]
            diff = p.tape[final + h, 4] - c
            np.testing.assert_array_equal(np.sign(diff), y[h][index, :3].argmax(1) - 1)
            np.testing.assert_allclose(
                1e4 * np.log1p(diff / c), y[h][index, 3], atol=1e-10, rtol=1e-10
            )
            independent[f"{size}_{h}"] = len(ids)
        # All interstitial origins must have both flanking, eligible 512-grid windows.
        medium = set(p.bank.ids[p.bank.fit["medium"][h]].tolist())
        candidates = medium.union(
            j + shift
            for j in medium
            if j + 512 in medium
            for shift in range(64, 512, 64)
        )
        large = set(p.bank.ids[p.bank.fit["large"][h]].tolist())
        np.testing.assert_array_equal(
            sorted(candidates & large), p.bank.ids[p.bank.fit["interior"][h]]
        )
        independent[f"interior_{h}"] = len(candidates & large)
        for pool in budget.POOLS:
            starts = p.bank.ids[p.bank.fit[pool][h]]
            count = 512 + np.minimum(512, np.diff(starts)).sum()
            assert count == proof[str(h)][pool]["history"]
        if (
            not set(p.bank.fit["small"][h])
            <= set(p.bank.fit["medium"][h])
            <= set(p.bank.fit["large"][h])
        ):
            raise ValueError("not nested")
    return dict(
        matched=proof,
        checked=independent,
        original=old,
        design=spec,
        real_weights=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
