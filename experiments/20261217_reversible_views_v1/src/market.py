"""Train-period arithmetic: do complementary observations carry common structure?"""

import hashlib
import json
from pathlib import Path
import numpy as np
from .pool import addresses
from .relative import relative

ROOT = Path(__file__).resolve().parents[1]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def panel(cache):
    spec = json.loads((ROOT / "configs/input.json").read_text())
    for key, v in spec["cache"].items():
        if digest(cache / key) != v:
            raise ValueError(key)
    c = json.loads((cache / "catalog.json").read_text())
    if c["inputs"] != spec["inputs_hash"] or c["design"] != spec["design_hash"]:
        raise ValueError("metadata")
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    rows = addresses(c["runs"], bars, 1, "train")
    idx = np.asarray([r[2] for r in rows], dtype="<i8")
    if (
        len(idx) != spec["candidates"]
        or hashlib.sha256(idx.tobytes()).hexdigest() != spec["candidate_sha"]
    ):
        raise ValueError("candidate pool")
    return bars, idx, np.array([r[1] for r in rows])


def channel(values, keep):
    # First remove absolute level and unconditional scale within each window.
    def profile(mask):
        groups = values[:, mask].reshape(len(values), 32, 8).mean(-1)
        centered = groups - groups.mean(1, keepdims=True)
        return centered / np.maximum(
            1e-14, np.linalg.norm(centered, axis=1, keepdims=True)
        )

    left, right = profile(keep), profile(~keep)
    align = (left * right).sum(1)
    shift = (left * np.roll(right, 11, axis=1)).sum(1)
    return np.sign(align - shift) * 0.5 + 0.5


def lower(blocks):
    rng = np.random.default_rng(451)
    return float(np.quantile(rng.choice(blocks, (2000, len(blocks))).mean(1), 0.025))


def screen(cache):
    bars, idx, blocks = panel(cache)
    rng = np.random.default_rng(1767)
    grouped = []
    for start in range(0, len(idx), 160):
        q = bars["x"][idx[start : start + 160, None] + np.arange(1, 513), :4]
        x = relative(q)
        # Only candle-internal prices. No access to close on the other side.
        keep = (rng.integers(2, size=(64, 1)) == np.arange(8)[None, :] // 4).flatten()
        drift = x[..., 1]
        amplitude = np.arcsinh(abs(drift) + x[..., 2] + x[..., 3])
        grouped.append(np.stack([channel(drift, keep), channel(amplitude, keep)], 1))
    outcomes = np.concatenate(grouped)
    byblock = np.stack([outcomes[blocks == b].mean(0) for b in np.unique(blocks)])
    return dict(
        candidates=len(idx),
        blocks=len(byblock),
        channels=["signed_body", "range"],
        micro=outcomes.mean(0).tolist(),
        block_mean=byblock.mean(0).tolist(),
        lower95=list(map(lower, byblock.T)),
        above_half=(byblock > 0.5).sum(0).tolist(),
        no_network=True,
    )
