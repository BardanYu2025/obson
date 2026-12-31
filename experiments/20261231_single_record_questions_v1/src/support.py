"""Old score and sample controls, with separately registered contrasts."""

from base import read, sha, ROOT, ensure, quiet
import numpy as np

FAMILY = 40


def bands(groups, contrasts):
    _, g, n = np.unique(groups, return_inverse=True, return_counts=True)
    eff = float(len(groups) ** 2 / (n @ n))
    s = np.column_stack([np.bincount(g, weights=v) for v in contrasts.values()])
    rng = np.random.default_rng(21601)
    w = rng.multinomial(len(n), np.ones(len(n)) / len(n), size=24000)
    t = 0.025 / FAMILY
    lo, hi = np.quantile((w @ s) / (w @ n)[:, None], [t, 1 - t], axis=0)
    return dict(
        n=len(g),
        blocks=len(n),
        effective=eff,
        effects={
            k: dict(
                delta=float(v.mean()),
                lo=float(a),
                hi=float(b),
                up=bool(eff >= 16 and a > 0),
            )
            for (k, v), a, b in zip(contrasts.items(), lo, hi, strict=True)
        },
    )


def npfile(p):
    with np.load(p, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def check(folder, manifest):
    for key, r in manifest.items():
        f = folder / key
        ensure(f.stat().st_size == r["bytes"] and sha(f) == r["sha256"], key)


def panel(market, folder):
    spec = read(ROOT / "configs/archive.json")
    check(folder, spec["files"])
    check(market, {"bars.i8": spec["tape"]})
    tape = np.memmap(market / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    idx = npfile(folder / "addresses.npz")
    offsets = idx["offsets"]
    q = np.arange(23004, len(offsets))
    ensure(len(q) == 12093 and (np.diff(np.sort(offsets)) >= 512).all(), "old offsets")
    ensure(
        tape[offsets[:23004] + 511, 0].max() < tape[offsets[q], 0].min(), "historical"
    )
    a = tape[offsets[:, None] + np.arange(512), 1:]
    ensure((a > 0).all(), "price")
    check0 = npfile(folder / "checks.npz")
    np.testing.assert_array_equal(check0["complex"], quiet(a[q]))
    return idx, a, q, check0
