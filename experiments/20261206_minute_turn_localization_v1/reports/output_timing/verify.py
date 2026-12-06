"""Run with PYTHONPATH set to this release and pass review.tar.gz and expert-prices.npz."""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
import numpy as np
from src.common import digest
from src.frozen import CFG, panel_digest
from src.scoring import timing

bundle, expert = map(Path, sys.argv[1:])
with tarfile.open(bundle, "r:gz") as tar:
    payload = tar.extractfile("download/embedding-prices.npz").read()
assert hashlib.sha256(payload).hexdigest() == CFG["new_prices_sha256"]
assert digest(expert) == CFG["reference_prices_sha256"]
with (
    np.load(io.BytesIO(payload), allow_pickle=False) as m,
    np.load(expert, allow_pickle=False) as p,
):
    assert panel_digest(m) == panel_digest(p) == CFG["panel_sha256"]

    def by_week(price):
        full = timing(price, m["truth"], m["wall"])
        weeks = m["week"]
        week = [
            timing(price[weeks == w], m["truth"][weeks == w], m["wall"][weeks == w])
            for w in np.unique(weeks)
        ]
        return dict(
            **full, weeks=len(week), positive_weeks=sum(v["excess"] > 0 for v in week)
        )

    results = {}
    for seed in (42, 43):
        results[f"P3-{seed}"] = by_week(p[f"P3-{seed}-fixed"])
        results[f"MoE-{seed}"] = by_week(m[f"moe-{seed}"])
    print(json.dumps(dict(panel=CFG["panel_sha256"], evidence=results), indent=2))
