"""Local read-only audit of addresses and training arithmetic. No model creation."""

import json
import os
from pathlib import Path

import numpy as np
from src.address import prepare_market
from src.data import load_market
from src.identity import CFG, read
from src.order import order_scores, reference_views
from src.statistics import dates, intervals
from src.train import planned_stream

g = Path(__file__).resolve().parents[1]
runs, b = load_market(Path(os.environ["BABEL_CACHE"]))
p, base = prepare_market(runs, b)
assert base["new_support"] == read(g / "configs/extra.json")
out = {
    "coverage": {k: v for k, v in base["new_support"].items() if k != "exposure"},
    "bound": base["market"],
    "training_input": {},
}
for seed in CFG["seeds"]:
    print(seed, flush=True)
    h = planned_stream(seed, b, p)
    assert len(h) == 64
    y = p["training"][p["index" + str(seed)]]
    assert all(len(set(r[:, 2])) == 1 and len(set(r[:, 3])) == 8 for r in y)
    out["training_input"][str(seed)] = h
train = {**p, "opposite": p["training"], "offday": np.full(len(p["training"]), -1)}
out["training_only"] = {}
for name, v in reference_views(b, train).items():
    a, raw = order_scores(v, train)
    out["training_only"][name] = {k: round(float(t["score"]), 9) for k, t in a.items()}
out["release_use"] = (
    "addresses and training arithmetic only, no network or development scoring"
)
print(out["training_only"], flush=True)
# Resolution stress: model-free equal per-parent shifts plus calendar noise.
rows = p["opposite"]
days = dates(p)
w = np.bincount(np.searchsorted(days, rows[:, 3])) / len(rows)
rng = np.random.default_rng(1812)
a = rng.standard_normal((82, len(days)))
a -= a @ w[:, None]
a /= np.sqrt(a**2 @ w[:, None])
gaps = {str(i): (0.03, 0.03 * w * row) for i, row in enumerate(a)}
co = intervals(gaps, days)
spread = np.array([v["half_width"] for v in co["simultaneous"].values()])
out["illustrative_block_sd_3pp"] = {
    "critical": co["critical"],
    "contrasts": len(gaps),
    "half_width_range": [float(spread.min()), float(spread.max())],
    "median": float(np.median(spread)),
}
print(out["illustrative_block_sd_3pp"])
print(json.dumps(out, indent=2))
