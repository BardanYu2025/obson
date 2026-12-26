"""Pre-training arithmetic only. Quotes are 1e-4 price units."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def verify(root):
    specs = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/tape.json").read_text()
    )
    for name, s in specs["files"].items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != s["sha256"]:
                raise ValueError(name)
    tape = np.memmap(root / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    idx = []
    ps = []
    for p, _, k, split, j, n in json.loads((root / "runs.json").read_text()):
        if k == 1 and split == "train":
            for i in range(j, j + n - 511, 512):
                idx.append(i)
                ps.append(p)
    if len(ps) != 39681 or len(set(ps)) != 39 or (np.diff(idx) < 512).any():
        raise ValueError("training panel mismatch")
    for start in range(0, len(idx), 512):
        w = tape[np.array(idx[start : start + 512])[:, None] + np.arange(512)]
        if (w[:, :, 0] >= np.datetime64("2022-10-01", "m").astype(int)).any():
            raise ValueError("cutoff")
        yield np.asarray(ps[start : start + 512]), w


def first_pair(q, first, other):
    # Only try swaps between the two exclusive sets. Keep both bodies valid.
    o, h, l, c = q.T
    for i in first:
        allowed = other[
            (l[other] <= min(o[i], c[i]))
            & (h[other] >= max(o[i], c[i]))
            & (l[i] <= np.minimum(o[other], c[other]))
            & (h[i] >= np.maximum(o[other], c[other]))
        ]
        if len(allowed):
            return int(i), int(allowed[0])
    return None


def check(q, i, j):
    def cost(p):
        return int((p[:, 1] - p[:, 2]).sum() + np.abs(p[1:, 0] - p[:-1, 3]).sum())

    y = []
    base = cost(q)
    for swap in [False, True]:
        for change in [False, True]:
            p = q.copy()
            if swap:
                p[[i, j], 1:3] = p[[j, i], 1:3]
            if change:
                p[-1, 3] = p[-1, 0]
            if (
                cost(p) != base
                or np.any(p[:, 1] < np.maximum(p[:, 0], p[:, 3]))
                or np.any(p[:, 2] > np.minimum(p[:, 0], p[:, 3]))
            ):
                raise ValueError("price integrity")
            y.append(int(p[i, 2] <= p[-1, 3] <= p[i, 1]))
    if y != [1, 0, 0, 1]:
        raise ValueError("interaction")
    return y


def measure(data):
    seen = set()
    blocks = set()
    counts = dict(
        positions=0,
        windows=0,
        hit=0,
        body=0,
        close=0,
        any_hit=0,
        both_exclusive=0,
        quartets=0,
    )
    for ps, w, offset, stop in data:
        q = w[:, :, 1:]
        x = q[:, offset:stop, :]
        o, h, l, c = x.transpose(2, 0, 1)
        a, b = q[:, -1, 3:4], q[:, -1, 0:1]
        hit = (l <= a) & (a <= h)
        alt = (l <= b) & (b <= h)
        counts["positions"] += hit.size
        counts["windows"] += len(q)
        counts["hit"] += int(hit.sum())
        counts["body"] += int(((np.minimum(o, c) <= a) & (a <= np.maximum(o, c))).sum())
        counts["close"] += int((a == c).sum())
        counts["any_hit"] += int(hit.any(1).sum())
        left = hit & ~alt
        right = alt & ~hit
        rows = np.flatnonzero(left.any(1) & right.any(1))
        counts["both_exclusive"] += len(rows)
        for m in rows:
            pair = first_pair(x[m], np.flatnonzero(left[m]), np.flatnonzero(right[m]))
            if pair is None:
                continue
            check(q[m], offset + pair[0], offset + pair[1])
            counts["quartets"] += 1
            seen.add(ps[m])
            blocks.add(int(w[m, -1, 0]) // (28 * 1440))
    rate = counts["hit"] / counts["positions"]
    fraction = 1 - counts["body"] / max(1, counts["hit"])
    support = (
        counts["any_hit"] >= 1000
        and fraction >= 0.1
        and counts["quartets"] >= 512
        and len(blocks) >= 16
        and len(seen) >= 20
    )
    return dict(
        **counts,
        rate=rate,
        always_no=1 - rate,
        wick_share=fraction,
        exact_close_recall=counts["close"] / max(1, counts["hit"]),
        quartet_products=len(seen),
        quartet_blocks=len(blocks),
        support=support,
    )


def curved():
    # D(x,y,r) = (x,y+r^2), derivative at r=0 annihilates its third coordinate.
    xy = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], np.float32)
    r = xy[:, 0] * xy[:, 1]

    def decode(z):
        return np.column_stack([z[:, 0], z[:, 1] + z[:, 2] ** 2])

    raw = np.column_stack([xy, r])
    corrected = raw.copy()
    corrected[:, 1] -= r**2
    replay = np.frombuffer(corrected.tobytes(), np.float32).reshape(-1, 3)
    return dict(
        uncorrected_error=float(np.max(np.abs(decode(raw) - xy))),
        corrected_error=float(np.max(np.abs(decode(replay) - xy))),
        linear_answer=replay[:, 2].tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    root = parser.parse_args().inputs
    ans = {}
    for tag, a, b in [("far", 0, 256), ("near", 256, 511)]:
        ans[tag] = measure((p, w, a, b) for p, w in verify(root))
    print(
        json.dumps(
            dict(**ans, curved=curved(), candidate_only=ans["far"]["support"]), indent=2
        )
    )


if __name__ == "__main__":
    main()
