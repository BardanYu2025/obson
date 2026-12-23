"""Only training-catalog arithmetic. Never call the model with market data."""

import os
from pathlib import Path
import numpy as np
from .identity import ROOT, CFG, read, sha


def count(lengths, cap):
    sizes = np.asarray(lengths, dtype=np.int64)
    assert len(sizes) > 0 and sizes.min() >= 1
    n = np.arange(1, cap + 1)
    full = int(np.maximum(0, sizes - cap + 1).sum())
    counts = np.array(
        [(sizes >= k).sum() for k in range(1, cap)] + [full], dtype=np.int64
    )
    total = int(sizes.sum())
    assert int(counts.sum()) == total
    far = np.maximum(n - (cap - 64), 0)
    return dict(
        runs=len(sizes),
        endpoints=total,
        full=full,
        cold=total - full,
        short_segments=int((sizes < cap).sum()),
        only_in_short_segments=int(sizes[sizes < cap].sum()),
        cold_before_first_full=int((cap - 1) * (sizes >= cap).sum()),
        nonoverlap_full=int((sizes // cap).sum()),
        length_mass=counts.tolist(),
        oldest64_mass=float((counts * (far / n)).sum() / total),
        oldest64_pairs=int(counts @ far),
        forward_bars=int(counts @ n),
    )


def split_totals(long_only, original, cap):
    # Original catalog counted EVERY legal aggregate before truncating runs.
    # The short runs have no rows in bars.bin. Only infer what the totals imply.
    assert long_only["short_segments"] == 0
    omitted = original["native_bars"] - long_only["endpoints"]
    assert original["short_runs"] <= omitted <= original["short_runs"] * (cap - 1)
    assert (
        omitted + long_only["cold_before_first_full"]
        == original["native_bars"] - long_only["full"]
    )
    return dict(
        native=original["native_bars"],
        full=long_only["full"],
        starts_kept_in_cache=long_only["cold_before_first_full"],
        omitted_bars=omitted,
        omitted_runs=original["short_runs"],
        fraction_full=long_only["full"] / original["native_bars"],
    )


def inspect():
    root = Path(os.environ["BABEL_CACHE"])
    meta = read(ROOT / "configs/binding.json")
    for name, h in meta["cache"].items():
        assert sha(root / name) == h
    cat = read(root / "catalog.json")
    assert (cat["inputs"], cat["design"]) == (meta["inputs_hash"], meta["design_hash"])
    data = np.memmap(root / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)])
    by_period = {}
    for step in CFG["source_periods"]:
        parts = [
            (p, c, s, n)
            for p, c, t, part, s, n in cat["runs"]
            if part == "train" and t == step
        ]
        assert parts
        sizes = []
        products = set()
        ids = set()
        last = -1
        max_error = 0.0
        endcut = np.datetime64("2022-10-01", "m").astype(int)
        for p, c, j, k in parts:
            assert j >= last and 0 < k <= len(data) - j
            last = j + k
            t = data["m"][j:last]
            assert (np.diff(t) >= step).all() and t[-1] < endcut
            sizes.append(k)
            products.add(p)
            ids.add((p, c))
            a = data["x"][j:last, 0]
            assert np.isfinite(a).all() and (a > 0).all()
            b = a.astype(np.float32).astype(np.float64)
            max_error = max(max_error, float((np.abs(np.log(b / a)) * 10000).max()))
        z = count(sizes, CFG["cap"])
        assert z["cold"] == z["only_in_short_segments"] + z["cold_before_first_full"]
        orig = cat["native"][str(step)]["train"]
        assert max(sizes) == orig["max_run"]
        by_period[str(step)] = dict(
            population=split_totals(z, orig, CFG["cap"]),
            **z,
            product_count=len(products),
            contracts=len(ids),
            max_fp32_open_bp=max_error,
        )
    assert by_period["1"]["nonoverlap_full"] == 39681
    return by_period
