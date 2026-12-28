"""Market arithmetic only, no model imports. Run from the repository root."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPANS = (64, 128, 512)
NOISE = 1e-8
BLOCK = 28 * 1440


def ensure(test, key):
    if not test:
        raise ValueError(key)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal():
    info = json.loads((ROOT / "release.json").read_text())
    ensure(info["id"] == ROOT.name, "wrong release")
    for name, digest in info["files"].items():
        ensure(sha(ROOT / name) == digest, name)
    return sha(ROOT / "release.json")


def windows(folder):
    for key, spec in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        f = folder / key
        ensure(f.stat().st_size == spec["bytes"] and sha(f) == spec["sha256"], key)
    rows = [
        (p, contract, i)
        for p, contract, period, split, start, n in json.loads(
            (folder / "runs.json").read_text()
        )
        if period == 1 and split == "train"
        for i in range(start, start + n - 511, 512)
    ]
    products = sorted({t[0] for t in rows})
    ensure(len(rows) == 39681 and len(products) == 39, "scope")
    ensure(
        not set(products).intersection({"lh", "IF", "sn", "OI", "SA"}), "sealed product"
    )
    ensure(all(prev[2] + 512 <= nxt[2] for prev, nxt in zip(rows, rows[1:])), "overlap")
    return rows, products[::5]


def center(d):
    t = d - d.mean(-1, keepdims=True)
    return t - t.mean(-2, keepdims=True)


def interaction(x):
    """x is [batch,16,quote count per cell]. Integrate centered CDF products."""
    b, w, n = x.shape
    ensure(w == 16, "cells")
    if n == 1:
        return -0.5 * center(np.abs(x[:, :8] - x[:, 8:].transpose(0, 2, 1)))
    flat = x.reshape(b, -1)
    order = np.argsort(flat, axis=1)
    dx = np.diff(np.take_along_axis(flat, order, axis=1), axis=1)
    # Ties have zero width. At interval k all ranks through k are included.
    steps = np.eye(16, dtype=np.int8)[order[:, :-1] // n]
    cdf = steps.cumsum(axis=1, dtype=np.int16) / n
    left, right = np.split(cdf, 2, axis=2)
    left -= left.mean(-1, keepdims=True)
    right -= right.mean(-1, keepdims=True)
    return (left * dx[:, :, None]).transpose(0, 2, 1) @ right


def ratios(x):
    """The global mirror keeps distances, so there are two distinct target tables."""
    natural = interaction(x)
    flipped = x.copy()
    flipped[:, 8:] *= -1
    mixed = (natural - interaction(flipped)) / 2
    return natural, mixed


def power(z):
    return (z * z).mean(axis=(-2, -1))


def residual(m):
    w = np.linalg.svd(m, compute_uv=False)
    total = np.square(w).sum(-1)
    return np.square(w[:, 1:]).sum(-1) / np.maximum(total, 1e-28)


def facts(q):
    hi, lo = q[..., 1], q[..., 2]
    h, low_id = hi.argmax(-1), lo.argmin(-1)
    unique = (
        ((hi == hi.max(-1, keepdims=True)).sum(-1) == 1)
        & ((lo == lo.min(-1, keepdims=True)).sum(-1) == 1)
        & (h != low_id)
    )
    seq = np.sign(h - low_id) * unique
    opposite = seq * np.sign(q[:, -1, 3] - q[:, 0, 0]) < 0
    return seq, opposite


def trajectory(cells):
    # One scalar per bar to preserve reflection through the high-low exchange.
    x = cells.reshape(len(cells), 16, -1, 4).mean(axis=-1)
    y = x - x.mean(-1, keepdims=True)
    return y[:, :8] @ y[:, 8:].transpose(0, 2, 1) / y.shape[-1]


def inspect(q, s, span, conflict):
    q = q[:, -span:]
    pivot = q[:, span // 2 - 1 : span // 2, 3:4]
    x = np.log(q / pivot) * (1e4 / s[:, None, None])
    cells = x.reshape(len(q), 16, -1)
    m = i = trajectory(cells)
    # Stronger oracle than a product of fixed summaries. Preserve rank test.
    # Explicit comparisons with start-end lines and pooled prices only.
    v = cells.reshape(len(q), 16, -1, 4).mean(-1)
    line = v[:, :, 0:1] + (v[:, :, -1:] - v[:, :, 0:1]) * np.linspace(0, 1, v.shape[-1])
    outline = trajectory(np.repeat(line[..., None], 4, axis=-1))
    zone = interaction(cells)
    # For disjoint price zones, the trajectory question can still be active.

    d = np.diff(q[..., 3], axis=1)
    peaks = (d[:, :-1] > 0) & (d[:, 1:] < 0)
    troughs = (d[:, :-1] < 0) & (d[:, 1:] > 0)
    hi = np.partition(q[..., 1], -2, axis=1)[:, -2:]
    lo = np.partition(q[..., 2], 1, axis=1)[:, :2]
    gap = np.minimum(np.log(hi[:, 1] / hi[:, 0]), np.log(lo[:, 1] / lo[:, 0])) * 1e4
    seq, opposite = facts(q)
    a, b = np.split(q, 2, axis=1)
    apart = (a[..., 1].max(1) < b[..., 2].min(1)) | (
        b[..., 1].max(1) < a[..., 2].min(1)
    )
    ensure(np.all(power(zone)[apart] < NOISE**2), "disjoint segments")
    return dict(
        opposed=opposite,
        unique=seq != 0,
        conflict=conflict,
        repeated=(peaks.sum(-1) >= 2) & (troughs.sum(-1) >= 2),
        small_gap=gap <= 1,
        disjoint=apart,
        m=power(m),
        i=power(i),
        rank1=residual(i),
        natural_rank1=residual(m),
        line_diff=power(m - outline),
        zone=power(zone),
        path_only=(power(zone) <= NOISE**2),
    )


def support(mask, product, block):
    _, n = np.unique(block[mask], return_counts=True)
    return dict(
        windows=int(mask.sum()),
        products=len(np.unique(product[mask])),
        blocks=len(n),
        effective=float(n.sum() ** 2 / (n @ n)) if len(n) else 0.0,
    )


def eligible(counts, min_n, min_products):
    return (
        counts["windows"] >= min_n
        and counts["products"] >= min_products
        and counts["effective"] >= 16
    )


def describe(t, product, block, reserved):
    live, mixed = t["m"] > NOISE**2, t["i"] > NOISE**2
    hard = mixed & (t["rank1"] >= 0.10)
    # Draw all blocks, with the same seed, including blocks with no qualifying windows.
    months, slots = np.unique(block, return_inverse=True)
    mult = np.random.default_rng(16528).multinomial(
        len(months), np.full(len(months), 1 / len(months)), 2000
    )
    sums = np.bincount(slots, weights=t["rank1"] * mixed)
    nt = np.bincount(slots, weights=mixed.astype(float))
    ok = bool((mult @ nt > 0).all())
    interval = (
        np.quantile((mult @ sums) / (mult @ nt), [0.025, 0.975]).tolist()
        if ok
        else [0.0, 1.0]
    )

    def group(mask):
        return dict(
            base=support(mask, product, block),
            natural=support(mask & live, product, block),
            mixed=support(mask & mixed, product, block),
            hard=support(mask & hard, product, block),
        )

    out = {
        name: group(t[name])
        for name in (
            "opposed",
            "unique",
            "conflict",
            "repeated",
            "small_gap",
            "disjoint",
            "path_only",
        )
    }
    out.update(
        all=group(np.ones_like(live)),
        held_products=group(reserved),
        held_opposed=group(reserved & t["opposed"]),
        training_products=group(~reserved),
        active_both=group(mixed & live),
    )

    def relative(numer, denom):
        return float(numer.sum() / denom.sum()) if denom.sum() else None

    audit = dict(
        mixed_rank1_equal_window_interval=interval,
        mixed_rank1_equal_window_mean=float(t["rank1"][mixed].mean())
        if mixed.any()
        else None,
        mixed_rank1_energy_weighted=relative(t["i"] * t["rank1"], t["i"]),
        natural_rank1_energy_weighted=relative(t["m"] * t["natural_rank1"], t["m"]),
        endpoint_interpolation_nse=relative(t["line_diff"], t["m"]),
        zone_live=int((t["zone"] > NOISE**2).sum()),
        natural_hard_and_opposed=group(hard & t["opposed"]),
        natural_hard_and_conflict=group(hard & t["conflict"]),
        natural_zero_mirror_active=int((~live & mixed).sum()),
        hard_natural_nonzero=int((hard & live).sum()),
    )
    keep = (
        eligible(out["all"]["hard"], 1000, 20)
        and interval[0] > 0.01
        and eligible(out["held_opposed"]["natural"], 100, 5)
    )
    return dict(groups=out, audit=audit, qualifies=bool(keep))


def run(folder):
    rows, reserve = windows(folder)
    p = np.asarray([a[0] for a in rows])
    starts = np.asarray([a[2] for a in rows])
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    times = tape[starts + 511, 0]
    ensure(times.max() < int(np.datetime64("2022-10-01", "m").astype(int)), "split")
    packs = {s: [] for s in SPANS}
    for k in range(0, len(rows), 64):
        q = tape[starts[k : k + 64, None] + np.arange(512), 1:]
        ensure((q > 0).all(), "price")
        scale = (
            1e4
            * (
                np.log(q[..., 1] / q[..., 2]).sum(1)
                + np.abs(np.log(q[:, 1:, 0] / q[:, :-1, 3])).sum(1)
            )
            / 512
        )
        s = np.where(scale == 0, 1.0, scale)
        conflict = facts(q)[0] * facts(q[:, -64:])[0] < 0
        for span in SPANS:
            packs[span].append(inspect(q, s, span, conflict))
    stats, alive = {}, []
    for span, pieces in packs.items():
        values = {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
        alive.append(values["m"] > NOISE**2)
        stats[str(span)] = describe(values, p, times // BLOCK, np.isin(p, reserve))
    return dict(
        windows=len(rows),
        first_start=int(tape[starts, 0].min()),
        last_end=int(times.max()),
        held=reserve,
        spans=stats,
        natural_active_histogram=np.bincount(
            np.sum(alive, axis=0), minlength=4
        ).tolist(),
        all_pass=all(m["qualifies"] for m in stats.values()),
    )


if __name__ == "__main__":
    stamp = seal()
    print(
        json.dumps(
            dict(release=stamp, market=run(Path(sys.argv[1]))),
            allow_nan=False,
            indent=2,
        )
    )
