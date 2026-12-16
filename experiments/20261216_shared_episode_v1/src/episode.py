"""Same time, distinct contracts. Frozen price-only arithmetic, no neural models."""

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


P = read(ROOT / "configs/plan.json")
BIND = read(ROOT / "configs/source.json")
DT = np.dtype([("time", "<i4"), ("quote", "<f8", 7)])


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity():
    sealed = ROOT / "release.json"
    if read(sealed)["id"] != ROOT.name:
        raise ValueError("release")
    for f, h in read(sealed)["files"].items():
        if sha(ROOT / f) != h:
            raise ValueError(f)

    def git(*a):
        return subprocess.check_output(["git", "-C", str(ROOT), *a])

    c = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    if (
        not c
        or git("show", c + ":experiments/" + ROOT.name + "/release.json")
        != sealed.read_bytes()
    ):
        raise ValueError("git")
    git("merge-base", "--is-ancestor", c, "refs/remotes/origin/codex/babel-next")
    return dict(commit=c, release=sha(sealed))


def timeline(runs, bars, part):
    if part not in ("train", "development"):
        raise ValueError(part)
    lookup = defaultdict(list)
    for pr, code, p, split, offset, n in runs:
        if split != part or p != 1 or n < 512:
            continue
        if pr in ("lh", "IF", "sn", "OI", "SA"):
            raise ValueError("held product")
        lookup[pr].append(
            (
                int(bars["time"][offset]),
                int(bars["time"][offset + n - 1]),
                code,
                offset,
                n,
            )
        )
    out = []
    for pr in sorted(lookup):
        choices = []
        entries = sorted(lookup[pr])
        for i, (start, end, ca, ia, na) in enumerate(entries):
            for begin, finish, cb, ib, nb in entries[i + 1 :]:
                if begin > end:
                    break
                if ca == cb:
                    continue
                a = bars["time"][ia : ia + na]
                b = bars["time"][ib : ib + nb]
                # A run is continuous in BOTH local clocks, and inside the same 28-day block.
                t, x, y = np.intersect1d(a, b, assume_unique=True, return_indices=True)
                if len(t) < 512:
                    continue
                block = t // (P["days"] * 1440)
                cuts = (
                    np.flatnonzero(
                        (np.diff(x) != 1) | (np.diff(y) != 1) | (np.diff(block) != 0)
                    )
                    + 1
                )
                for u, v in zip(np.r_[0, cuts], np.r_[cuts, len(t)], strict=True):
                    for k in range(u, v - 511, 512):
                        choices.append(
                            (
                                int(t[k + 511]),
                                int(t[k]),
                                ca,
                                cb,
                                int(ia + x[k]),
                                int(ib + y[k]),
                                int(block[k]),
                            )
                        )
        last = -1
        for end, start, ca, cb, ia, ib, block in sorted(choices):
            if start <= last:
                continue
            if not np.array_equal(
                bars["time"][ia : ia + 512], bars["time"][ib : ib + 512]
            ):
                raise ValueError("clock")
            out.append((pr, ca, cb, ia, ib, start, end, block))
            last = end
    return out


def extract(rows, bars):
    ix = np.asarray([r[3:5] for r in rows])
    idx = ix[:, :, None] + np.arange(512)
    a = bars["quote"][idx, :4]
    if not np.isfinite(a).all() or np.min(a) <= 0:
        raise ValueError("quote")
    return a.reshape(len(rows), 2, 16, 32, 4), bars["time"][idx[:, 0]].reshape(
        len(rows), 16, 32
    )


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm < 1e-10, 1, norm)


def residual(x):
    # Remove intercept and best linear slope on each field, independently per patch.
    t = np.arange(x.shape[-1], dtype=float)
    t -= t.mean()
    y = x - x.mean(-1, keepdims=True)
    z = y - (y * t).sum(-1, keepdims=True) * t / (t @ t)
    return np.where(abs(z) < 1e-9, 0.0, z)


def fields(q):
    return unit(residual(q.swapaxes(-1, -2)).reshape(*q.shape[:3], 128))


def moment_map(x):
    # Symmetric covariance, the second chart is neither the teacher nor a label.
    a, b = (x[:, j].reshape(-1, x.shape[-1]) for j in [0, 1])
    center = (a.mean(0) + b.mean(0)) / 2
    a = a - center
    b = b - center
    within = (a.T @ a + b.T @ b) / (2 * len(a))
    cross = (a.T @ b + b.T @ a) / (2 * len(a))
    order, basis = np.linalg.eigh(within)
    reg = P["regularizer"] * np.trace(within) / len(within)
    if reg <= 0:
        raise ValueError("no variation")
    z = basis / np.sqrt(order + reg)
    values, directions = np.linalg.eigh(z.T @ cross @ z)
    return center, z[:, -16:], z @ directions[:, -16:], values[-16:]


def options(q, moments):
    c = q[..., 3]
    span = np.ptp(c, axis=-1, keepdims=True)
    rounded = np.rint(
        255 * (c - c.min(-1, keepdims=True)) / np.where(span == 0, 1.0, span)
    ).astype("u1")

    def paired(x):
        means = x.reshape(*x.shape[:-1], 16, 2).mean(-1)
        return unit(residual(means))

    z = fields(q)
    mu, unpaired, shared, _ = moments
    for key, val in [
        ("byte", unit(residual(rounded.astype(float)))),
        ("pairclose", paired(c)),
        ("pairmid", paired((q[..., 1] + q[..., 2]) / 2)),
        ("multi_vector", z),
        ("unpaired", (z - mu) @ unpaired),
        ("shared", (z - mu) @ shared),
    ]:
        if key not in ("byte", "multi_vector"):
            val = val.astype("f2").astype(float)
            if not np.isfinite(val).all():
                raise ValueError("nonfinite state")
        yield key, unit(val)


def successes(a, b):
    # Average both search directions and give a fractional hit to a tied best.
    scores = a @ b.transpose(0, 2, 1)
    scores = np.round(scores, 10)

    def hits(x):
        mask = x == x.max(2, keepdims=True)
        return np.diagonal(mask, axis1=1, axis2=2) / mask.sum(2)

    return (hits(scores) + hits(scores.transpose(0, 2, 1))) / 2


def wrong_clock(rows, clock):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row[0], (clock[i] % 1440).tobytes())].append(i)
    pairs = [
        (k, j)
        for g in groups.values()
        if len(g) > 1
        for k, j in zip(g, g[1:] + g[:1], strict=True)
    ]
    return np.array(pairs, dtype=int).reshape(-1, 2)


def test_panel(rows, bars, moments):
    q, t = extract(rows, bars)
    wrong = wrong_clock(rows, t)
    product = np.array([r[0] for r in rows])
    blocks, ix = np.unique([r[-1] for r in rows], return_inverse=True)
    draws = np.random.default_rng(P["seed"]).multinomial(
        len(blocks), [1 / len(blocks)] * len(blocks), size=P["moves"]
    )
    paths = {}
    scores = {}
    for method, rep in options(q, moments):
        a, b = rep[:, 0], rep[:, 1]
        paired = successes(a, b)
        mean = paired.mean(1)
        paths[method] = mean
        intact = (np.diff(t, axis=2) == 1).all(2)
        left_ids, right_ids = wrong.T
        scores[method] = dict(
            top1=float(mean.mean()),
            by_slot=paired.mean(0).tolist(),
            by_product={
                k: float(mean[product == k].mean()) for k in np.unique(product)
            },
            intact_queries=float(paired[intact].mean()) if intact.any() else None,
            time_scramble=float(successes(a, np.roll(b, 7, axis=1)).mean()),
            same_clock_wrong_day=float(successes(a[left_ids], b[right_ids]).mean())
            if len(wrong)
            else None,
            same_clock_original=float(mean[left_ids].mean()) if len(wrong) else None,
        )
    gains = {}
    for k, v in paths.items():
        if k == "shared":
            continue
        diff = paths["shared"] - v
        counts = np.bincount(ix)
        sums = np.bincount(ix, weights=diff)
        boot = (draws @ sums) / (draws @ counts)
        gains[k] = dict(
            gain=float(diff.mean()),
            ci=np.quantile(boot, [0.025, 0.975]).tolist(),
            positive_blocks=int((sums > 0).sum()),
        )
    return dict(
        episodes=len(rows),
        products=len(np.unique(product)),
        blocks=blocks.tolist(),
        same_clock_count=len(wrong),
        product_counts={k: int((product == k).sum()) for k in np.unique(product)},
        scores=scores,
        shared_minus=gains,
    )


def main():
    meta = identity()
    cache = Path(sys.argv[1])
    for name, h in BIND["cache"].items():
        if sha(cache / name) != h:
            raise ValueError(name)
    bars = np.memmap(cache / "bars.bin", dtype=DT, mode="r")
    runs = read(cache / "catalog.json")["runs"]
    train, dev = [timeline(runs, bars, k) for k in ["train", "development"]]
    if max(k[6] for k in train) >= min(k[5] for k in dev):
        raise ValueError("chronology")
    moments = moment_map(fields(extract(train, bars)[0]))
    result = test_panel(dev, bars, moments)
    body = dict(
        meta=meta,
        train=len(train),
        eigenvalues=moments[-1].tolist(),
        development=result,
    )
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    for part, rows in [("train", train), ("development", dev)]:
        address = folder / (part + ".json")
        with address.open("x") as stream:
            json.dump(rows, stream)
        body[part + "_hash"] = sha(address)
    with (folder / "review.json").open("x") as stream:
        json.dump(body, stream, indent=2, allow_nan=False)
    print(
        "Train episodes",
        len(train),
        "development",
        len(dev),
        "products",
        result["products"],
        "blocks",
        len(result["blocks"]),
    )
    print({k: round(v["top1"], 4) for k, v in result["scores"].items()})


if __name__ == "__main__":
    main()
