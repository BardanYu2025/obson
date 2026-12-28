"""One predeclared counterexample and support check. No networks."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 4093
BLOCK = 28 * 1440
NAMES = ("seam", "range_first", "mean_first")


def require(ok):
    if not ok:
        raise ValueError("audit invariant")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def addresses(path):
    for file, ref in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        p = path / file
        require(p.stat().st_size == ref["bytes"] and digest(p) == ref["sha256"])
    rows = []
    for product, contract, k, split, start, n in json.loads(
        (path / "runs.json").read_text()
    ):
        if k == 1 and split == "train":
            require(product not in {"lh", "IF", "sn", "OI", "SA"})
            rows.extend(
                (product, contract, t) for t in range(start, start + n - 511, 512)
            )
    require(len(rows) == 39681 and len(set(r[0] for r in rows)) == 39)
    require(all(b[2] >= a[2] + 512 for a, b in zip(rows, rows[1:])))
    return rows


def cuts(x):
    # time, O, H, L, C. i is the first row of the following stretch.
    edges = [0, *list(np.flatnonzero(np.diff(x[:, 0]) != 1) + 1), len(x)]
    j = np.diff(edges).argmax()
    left, right = edges[j], edges[j + 1]
    pivots = np.flatnonzero(x[left : right - 1, 4] == x[left + 1 : right, 1]) + left + 1
    if len(pivots) < 3:
        return None
    prices = x[pivots, 1]
    counts = Counter(prices.tolist())
    p = min(counts, key=lambda v: (-counts[v], v))
    k = (counts[p] - 1) // 2
    if k < 1:
        return None
    a, b, c = map(int, pivots[prices == p][[0, k, 2 * k]])
    if min(b - a, c - b) < 2 or (c - a) * 2 < len(x):
        return None
    return a, b, c


def change(x, abc):
    a, b, c = abc
    swapped = x.copy()
    swapped[a:c, 1:] = np.concatenate([x[b:c, 1:], x[a:b, 1:]])
    return swapped


def seam(x, abc):
    total = 0
    for i in abc:
        _, o, h, low, c = map(int, x[i])
        _, u, v, w, z = map(int, x[i - 1])
        total += abs((c - o) - (z - u)) + abs((h - low) - (v - w))
    return total


def evidence(x):
    abc = cuts(x)
    if abc is None:
        return None
    a, b, c = abc
    swap = change(x, abc)
    if np.array_equal(swap, x):
        return None
    other = (a, a + c - b, c)
    require(cuts(swap) == other and np.array_equal(change(swap, other), x))
    # Reassembled interiors are permutations, and all three changed seams
    # on either side have equal close and next open.
    for y, pts in ((x, abc), (swap, other)):
        require(all(y[j - 1, 4] == y[j, 1] == x[a, 1] for j in pts))

    def mean_diff(v):
        return int(v[a:b].sum()) * (c - b) - int(v[b:c].sum()) * (b - a)

    return np.sign(
        [
            seam(swap, other) - seam(x, abc),
            mean_diff(x[:, 2] - x[:, 3]),
            mean_diff(x[:, 4]),
        ]
    ), c - a


def summarize(records, rng):
    if not records:
        return {"n": 0, "support": False}
    counts = Counter(r[0] for r in records)
    blocks, idx, n = np.unique(
        [r[1] for r in records], return_inverse=True, return_counts=True
    )
    effective = float(n.sum() ** 2 / (n @ n))
    left, right = [np.stack([r[i][0] for r in records]) for i in (2, 3)]
    cols = np.column_stack((left, right, left * right))
    vals = 0.5 + 0.5 * cols
    hits = np.zeros((len(n), vals.shape[1]))
    np.add.at(hits, idx, vals)
    replicas = rng.integers(0, len(n), size=(2000, len(n)))
    boot = hits[replicas].sum(1) / n[replicas].sum(1)[:, None]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    summary = {}
    for j, which in enumerate(["old", "recent", "product"]):
        summary[which] = {}
        for k, name in enumerate(NAMES):
            i = j * 3 + k
            summary[which][name] = dict(
                p=float(vals[:, i].mean()),
                lo=float(lo[i]),
                hi=float(hi[i]),
                ties=int((cols[:, i] == 0).sum()),
                flag=bool(lo[i] > 0.5 or hi[i] < 0.5),
            )
    return dict(
        n=len(records),
        products=len(counts),
        at_least_50=sum(v >= 50 for v in counts.values()),
        blocks=len(blocks),
        effective=effective,
        by_product=dict(sorted(counts.items())),
        span_median=[float(np.median([r[i][1] for r in records])) for i in [2, 3]],
        support=len(records) >= 1000 and len(counts) >= 20 and effective >= 16,
        attacks=summary,
    )


def market(path):
    rows = addresses(path)
    tape = np.memmap(path / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    stats = {n: [] for n in [64, 128, 512]}
    for product, _, i in rows:
        x = tape[i : i + 512]
        require(x[:, 1:].min() > 0 and x[:, 1:].max() < np.iinfo("i8").max // 65536)
        require(np.all(np.diff(x[:, 0]) > 0))
        for n, records in stats.items():
            width = n // 4
            first = evidence(x[-n : -n + width])
            if first is not None:
                last = evidence(x[-width:])
                if last is not None:
                    records.append((product, int(x[-1, 0] // BLOCK), first, last))
    rng = np.random.default_rng(6721)
    return dict(
        rows=len(rows),
        rows_sha256=hashlib.sha256(
            json.dumps(rows, ensure_ascii=False).encode()
        ).hexdigest(),
        panels={str(n): summarize(records, rng) for n, records in stats.items()},
    )


def cross(z):
    return (z[0, 0] - z[0, 1] - z[1, 0] + z[1, 1]) / 4


def proof():
    # Entries (--,-+,+-,++). Entries are joint probabilities conditional on one orbit.
    cases = dict(
        independent=[[0.04, 0.16], [0.16, 0.64]],
        interaction=[[0.4, 0.1], [0.1, 0.4]],
        both=[[0.2, 0.1], [0.2, 0.5]],
    )
    result = {}
    for name, d in cases.items():
        p = np.array(d)
        prod = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
        effect = cross(np.log(p))
        gain = float((p * np.log(p / prod)).sum())
        require(abs(cross(np.log(prod))) < 1e-14 and gain >= -1e-14)

        # With the true one-side marginals fixed, the initial score
        # difference is E_prod[ij] - E_p[ij]. Check it by finite differences.
        def ce(step):
            parity = np.array([[1.0, -1.0], [-1.0, 1.0]])
            q = prod * np.exp(step * parity)
            return -(p * np.log(q / q.sum())).sum()

        grad = float(4 * cross(prod - p))
        fd = float((ce(1e-5) - ce(-1e-5)) / 2e-5)
        require(abs(grad - fd) < 1e-8)
        result[name] = dict(
            initial_gradient=grad,
            numerical_gradient=fd,
            p=p.tolist(),
            same_probability=float(p.trace()),
            log_interaction=float(effect),
            gain_nats=gain,
        )
    i = np.array([[-1], [1.0]])
    j = i.T
    z = np.stack(np.broadcast_arrays(i + 1, j + 2, np.ones((2, 2))), axis=-1)
    result["additive_norm"] = float(np.linalg.norm(cross(z)))
    result["normalize_before_cross"] = float(
        np.linalg.norm(cross(z / np.linalg.norm(z, axis=-1, keepdims=True)))
    )
    result["multiply"] = float(cross(i * j))
    return result


def preservation():
    rng = np.random.default_rng(1986)
    # FP32 finite bit patterns, one row per exponent, including subnormals.
    shape = (255, WIDTH)
    bits = rng.integers(0, 1 << 23, size=shape, dtype=np.uint32)
    bits |= np.arange(255, dtype=np.uint32)[:, None] << 23
    bits |= rng.integers(0, 2, size=shape, dtype=np.uint32) << 31
    bits[0, :4] = [0, 0x80000000, 1, 0x80000001]
    bits[-1, :2] = [0x7F7FFFFF, 0xFF7FFFFF]
    a = bits.view(np.float32)
    # Even positions change, odd positions do not. One app-specific scale
    # per changed position, computed deterministically from unchanged values.
    untouched = a[:, 1::2].copy()
    edited = a[:, ::2].copy()

    def factors(raw):
        u = raw.astype(np.float64)
        b = u / (1 + np.abs(u))
        return np.exp2(np.column_stack([b, b[:, 0]]))

    g = factors(untouched)
    out = edited.astype(np.float64) * g
    correct = factors(untouched.copy())
    require(np.array_equal(correct, g))

    def trial(saved, divisor):
        encoded = saved.tobytes()
        read = np.frombuffer(encoded, dtype=saved.dtype).reshape(saved.shape)
        with np.errstate(over="ignore", invalid="ignore"):
            back = (read.astype(np.float64) / divisor).astype(np.float32)
        return dict(
            words=int(back.size),
            different=int((back.view(np.uint32) != edited.view(np.uint32)).sum()),
            nonfinite=int((~np.isfinite(back)).sum()),
        )

    with np.errstate(over="ignore"):
        narrow = out.astype(np.float32)
    return dict(
        bytes_mixed=4 * (WIDTH // 2 + 3) + 8 * ((WIDTH + 1) // 2),
        f32=trial(narrow, correct),
        mixed=trial(out, correct),
        different_inverse=trial(out, correct * (1 + 1e-6)),
    )


if __name__ == "__main__":
    for key, value in json.loads((ROOT / "release.json").read_text())["files"].items():
        require(digest(ROOT / key) == value)
    print(
        json.dumps(
            dict(
                artificial=proof(),
                precision=preservation(),
                training=market(Path(sys.argv[1])),
            ),
            allow_nan=False,
            indent=2,
        )
    )
