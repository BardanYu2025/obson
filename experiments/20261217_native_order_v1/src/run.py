"""Independent authentic question availability. Arithmetic only."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .market import ROOT, digest, panel


def facts(p):
    o, h, low, c = p.transpose(2, 0, 1)
    if not (
        np.isfinite(p).all()
        and (p > 0).all()
        and (np.maximum(o, c) <= h).all()
        and (np.minimum(o, c) >= low).all()
    ):
        raise ValueError("invalid prices")
    first_h, first_l = h.argmax(1), low.argmin(1)
    distinct = first_h != first_l
    order = (first_h < first_l).astype(np.int64)
    unique = ((h == h.max(1, keepdims=True)).sum(1) == 1) & (
        (low == low.min(1, keepdims=True)).sum(1) == 1
    )
    spread = (h.max(1) - low.min(1)) / o[:, 0]
    band = np.floor(np.log(np.maximum(spread, 1e-24)) / np.log(1.5)).astype(np.int64)
    direction = np.sign(c[:, -1] - o[:, 0]).astype(np.int64)
    return distinct, order, unique, direction, band


def assemble(rows, phase, ok, order, side, band, rng):
    """Candidates always matched within a time block. Reserve disjoint references."""
    groups = defaultdict(lambda: [[], []])
    refs = defaultdict(list)
    for i in rng.permutation(np.flatnonzero(ok)).tolist():
        prod, block = rows[i][:2]
        cat = (phase[i], side[i], band[i])
        if rng.integers(3) == 0:
            refs[cat + (order[i],)].append(i)
        else:
            groups[(block, prod, cat)][order[i]].append(i)
    pool = []
    for (block, prod, cat), (aa, bb) in groups.items():
        for a, b in zip(aa, bb):
            pool.append((block, prod, cat, a, b))
    rng.shuffle(pool)
    triples = []
    for block, prod, cat, a, b in sorted(pool, key=lambda x: x[0]):
        target = rng.integers(2)
        choices = refs[cat + (target,)]
        for j, i in enumerate(choices):
            if rows[i][1] < block and rows[i][0] != prod:
                choices.pop(j)
                if rng.integers(2):
                    a, b = b, a
                triples.append([i, a, b])
                break
    out = np.asarray(triples, dtype="<i8").reshape(-1, 3)
    if len(np.unique(out)) != out.size:
        raise ValueError("reused window")
    for i, a, b in out:
        if not (
            rows[i][1] < rows[a][1]
            and rows[i][0] != rows[a][0]
            and rows[a][:2] == rows[b][:2]
            and order[a] != order[b]
            and all(v[i] == v[a] == v[b] for v in (phase, side, band))
        ):
            raise ValueError("match")
    return out, len(pool)


def votes(prices, tri, order):
    q, a, b = tri.T
    target = np.where(order[q] == order[a], 1, -1)
    start = prices[:, 0, 0:1]
    path = np.log(prices[:, :, 3] / start)
    diff = np.diff(path, axis=1, prepend=0.0)
    residual = path - path[:, -1:] * np.arange(1, 17) / 16

    def choose(x):
        x = x - x.mean(1, keepdims=True)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
        gap = (x[q] * (x[a] - x[b])).sum(1) * target
        return np.where(abs(gap) < 1e-10, 0.5, (gap > 0).astype(float))

    return {
        k: choose(x)
        for k, x in [("log_close", path), ("log_change", diff), ("detrended", residual)]
    }


def investigate(cache):
    bars, idx, rows = panel(cache)
    rng = np.random.default_rng(571205)
    phase = rng.integers(2, size=len(idx))
    offsets = 16 * rng.integers(1, 30, size=len(idx)) + 8 * phase
    ii = idx[:, None] + 1 + offsets[:, None] + np.arange(16)
    p = bars["x"][ii, :4]
    contiguous = (np.diff(bars["m"][ii], axis=1) == 1).all(1)
    distinct, order, unique, side, band = facts(p)
    tri, pairs = assemble(rows, phase, contiguous & distinct, order, side, band, rng)
    hit = votes(p, tri, order)
    report = {}
    for i, name in enumerate(("aligned", "shifted")):
        keep = phase[tri[:, 0]] == i
        q, a, b = tri[keep].T
        times = np.array([rows[j][1] for j in a])
        blocks = np.unique(times)
        strong = unique[q] & unique[a] & unique[b]
        report[name] = dict(
            count=len(q),
            blocks=len(blocks),
            candidate_products=len({rows[j][0] for j in a}),
            left_correct=int((order[q] == order[a]).sum()),
            high_first=int(order[q].sum()),
            all_three_unique=int(strong.sum()),
            qualified=len(q) >= 150 and len(blocks) >= 20,
            baselines={
                k: dict(
                    micro=float(v[keep].mean()) if len(q) else None,
                    block_mean=float(
                        np.mean([v[keep][times == t].mean() for t in blocks])
                    )
                    if len(q)
                    else None,
                    unique=float(v[keep][strong].mean()) if strong.any() else None,
                )
                for k, v in hit.items()
            },
        )
    return dict(
        windows=len(idx),
        continuous=int(contiguous.sum()),
        eligible=int((contiguous & distinct).sum()),
        pairs=pairs,
        matched=len(tri),
        groups=report,
        qualified=all(x["qualified"] for x in report.values()),
        address_sha256=hashlib.sha256(
            np.stack([idx[tri], offsets[tri]], axis=-1).astype("<i8").tobytes()
        ).hexdigest(),
        release=digest(ROOT / "release.json"),
        real_model=False,
        split="train",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.isalnum() or np.__version__ != "2.3.3":
        raise ValueError("identity")
    for p, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        if digest(ROOT / p) != h:
            raise ValueError(p)
    folder = ROOT / "runs" / args.run
    folder.mkdir(parents=True, exist_ok=False)
    data = investigate(args.cache)
    (folder / "results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    print(data, flush=True)


if __name__ == "__main__":
    main()
