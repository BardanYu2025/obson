"""Only arithmetic on prequalified training windows. No torch, no held-out scoring."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .pool import addresses
from .relative import relative, restore

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    seal = json.loads((root / "release.json").read_text())
    if seal["id"] != root.name or np.__version__ != "2.3.3":
        raise ValueError("version")
    for name, digest in seal["files"].items():
        if sha(root / name) != digest:
            raise ValueError(name)


def audit(cache):
    spec = json.loads((ROOT / "configs/input.json").read_text())
    for name, digest in spec["cache"].items():
        if sha(cache / name) != digest:
            raise ValueError(name)
    catalog = json.loads((cache / "catalog.json").read_text())
    if (
        catalog["inputs"] != spec["inputs_hash"]
        or catalog["design"] != spec["design_hash"]
    ):
        raise ValueError("source")
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    pool = addresses(catalog["runs"], bars, 1, "train")
    idx = np.array([r[2] for r in pool], dtype="<i8")
    if (
        len(idx) != spec["candidates"]
        or hashlib.sha256(idx.tobytes()).hexdigest() != spec["candidate_sha"]
    ):
        raise ValueError("qualified training parents")
    old_clip, old_open, gap, worst = 0, 0, 0, 0.0
    errors = np.zeros(4, dtype=np.int64)
    control32 = errors.copy()
    worst_grid = 0.0
    for start in range(0, len(idx), 128):
        # Exactly the later 512 bars of each disjoint 513-bar training candidate.
        q = bars["x"][idx[start : start + 128, None] + np.arange(1, 513), :4]
        exact = relative(q)
        x = np.sinh(np.arcsinh(exact))
        recovered = restore(x, q[:, 0, 0])
        units = np.rint(q * 10000).astype(np.int64)
        if np.max(abs(q * 10000 - units)) > 1e-5:
            raise ValueError("source quote precision")
        grid = np.gcd.reduce(abs(units - units[:, :1, :1]).reshape(len(q), -1), axis=1)
        grid = np.maximum(1, grid[:, None])
        o, h, low, c = units.transpose(2, 0, 1)
        # Exposure to the previous two distance caps. This is NOT a model error count.
        old_clip += int(np.sum(((h - c) > 3 * grid) | ((c - low) > 3 * grid)))
        old_open += int(np.sum(o[:, 1:] != c[:, :-1]))
        gap += int(np.count_nonzero(x[:, 1:, 0]))
        control32 += np.sum(
            np.rint(restore(exact.astype(np.float32), q[:, 0, 0]) * 10000) != units,
            axis=(0, 1),
        )
        worst_grid = max(
            worst_grid, float(np.max(abs(recovered - q) * 10000 / grid[:, :, None]))
        )
        worst = max(worst, float(np.max(abs(recovered - q))))
        errors += np.sum(np.rint(recovered * 10000) != units, axis=(0, 1))
    return dict(
        split="train",
        period=1,
        candidates=len(idx),
        bars=len(idx) * 512,
        products=len({s[0] for s in pool}),
        input_dtype="float64",
        preprojection="asinh",
        anchor="first_open_float64_external",
        max_abs_price_error=worst,
        changed_fields_at_1e_4=errors.tolist(),
        float32_control_changed_fields_at_1e_4=control32.tolist(),
        max_abs_error_in_window_grids=worst_grid,
        gaps=old_open,
        nonzero_gap_features=gap,
        old_distance_exceeds_3=old_clip,
        neural_market_inference=False,
        ok=bool(
            not errors.any()
            and gap == old_open
            and control32.tolist() == [99074, 99381, 99161, 99387]
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    verify(ROOT)
    result = audit(args.cache)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
