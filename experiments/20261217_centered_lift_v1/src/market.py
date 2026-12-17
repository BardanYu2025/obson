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


def matched_clock(cache):
    """Harder distractor: same product, identical 512 local clock addresses."""
    bars, idx, blocks = panel(cache)
    runs = json.loads((cache / "catalog.json").read_text())["runs"]
    product = np.array([r[0] for r in addresses(runs, bars, 1, "train")])
    count = len(idx)
    feats = np.empty((count, 2, 2, 32))
    times = {}
    rng = np.random.default_rng(407)
    keep = (rng.integers(2, size=(64, 1)) == np.arange(8)[None, :] // 4).flatten()
    for start in range(0, count, 128):
        pos = idx[start : start + 128, None] + np.arange(1, 513)
        frames = bars[pos]
        x = relative(frames["x"][..., :4])
        body = x[..., 1]
        for j, a in enumerate((body, np.arcsinh(abs(body) + x[..., 2] + x[..., 3]))):
            for i, k in enumerate((keep, ~keep)):
                v = a[:, k].reshape(len(x), 32, 8).mean(2)
                v = v - v.mean(1, keepdims=True)
                feats[start : start + len(v), i, j] = v / np.maximum(
                    1e-14, np.linalg.norm(v, axis=1, keepdims=True)
                )
        for t, clock in enumerate(frames["m"] % 1440):
            key = (product[start + t], clock.astype("<i2").tobytes())
            times.setdefault(key, []).append(start + t)
    pairs = []
    for group in times.values():
        # Exactly two separate nonoverlapping parents and two different blocks.
        remaining = list(reversed(group))
        while len(remaining) > 1:
            a = remaining.pop()
            if blocks[remaining[0]] != blocks[a]:
                pairs.append((a, remaining.pop(0)))
    if not pairs:
        return {"pairs": 0}
    first, second = np.asarray(pairs).T
    win = []
    for a, b in [(first, second), (second, first)]:
        diff = (feats[a, 0] * (feats[a, 1] - feats[b, 1])).sum(-1)
        win.append(np.sign(diff) * 0.5 + 0.5)
    return dict(
        pairs=len(pairs),
        products=len(np.unique(product[first])),
        channels=["signed_body", "range"],
        symmetric_hit=np.mean(win, axis=(0, 1)).tolist(),
    )
