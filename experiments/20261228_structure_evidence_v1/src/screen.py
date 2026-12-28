"""Frozen design. Use bars in the training split only. No model or fit."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def addresses(folder):
    for name, ref in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        path = folder / name
        with path.open("rb") as f:
            if (
                path.stat().st_size != ref["bytes"]
                or hashlib.file_digest(f, "sha256").hexdigest() != ref["sha256"]
            ):
                raise ValueError(name)
    for product, contract, k, part, start, n in json.loads(
        (folder / "runs.json").read_text()
    ):
        if k == 1 and part == "train":
            for i in range(start, start + n - 511, 512):
                yield product, contract, i


def order(high, low):
    unique = ((high == high.max(1, keepdims=True)).sum(1) == 1) & (
        (low == low.min(1, keepdims=True)).sum(1) == 1
    )
    return np.sign(high.argmax(1) - low.argmin(1)) * unique


def context(c, length):
    tail = c[:, -16:]
    old = c[:, -length:-16]
    return np.sign(np.sign(tail[:, :, None] - old[:, None, :]).sum((1, 2)))


def compute(q):
    o, h, low, c = q.transpose(2, 0, 1)
    eight = c.reshape(len(c), 8, 64).sum(2)
    return dict(
        drift=np.sign(c[:, -1] - o[:, 0]),
        truth=order(h, low),
        same=h.argmax(1) // 64 == low.argmin(1) // 64,
        coarse=order(eight, eight),
        close=order(c, c),
        tail=np.sign(c[:, -1] - o[:, -16]),
        **{str(k): context(c, k) for k in (64, 128, 512)},
    )


def coverage(p, b, mask):
    n = np.unique(b[mask], return_counts=True)[1]
    return dict(
        windows=int(mask.sum()),
        products=len(np.unique(p[mask])),
        blocks=len(n),
        effective=float(n.sum() ** 2 / (n @ n)) if len(n) else None,
    )


def stats(p, b, d):
    y = d["truth"]
    valid = (y != 0) & (d["drift"] != 0)
    signs = (-1, 1)
    cells = [(d["drift"] == i) & (y == j) for i in signs for j in signs]
    ans = {
        "all": coverage(p, b, np.ones(len(p), bool)),
        "eligible": coverage(p, b, valid),
        "cells": [int(x.sum()) for x in cells],
        "order": {},
    }
    for key in ("drift", "coarse", "close"):
        ok = d[key] == y
        vals = [float(ok[a].mean()) if a.any() else None for a in cells]
        ans["order"][key] = dict(
            correct=int(ok[valid].sum()),
            n=int(valid.sum()),
            rate=float(ok[valid].mean()) if valid.any() else None,
            by_cell=vals,
            balanced=float(np.mean(vals)) if None not in vals else None,
            tied=int((valid & (d[key] == 0)).sum()),
        )
    local = valid & d["same"]
    ans["same_block"] = dict(
        n=int(local.sum()), coarse_correct=int((local & (y == d["coarse"])).sum())
    )
    signed = d["64"] * d["512"]
    flip = signed < 0
    ans["context"] = dict(
        flip=coverage(p, b, flip),
        ties=int((signed == 0).sum()),
        same=int((signed > 0).sum()),
        by_tail={str(i): coverage(p, b, flip & (d["tail"] == i)) for i in [-1, 0, 1]},
        sign_counts={
            str(k): [int((d[str(k)] == i).sum()) for i in [-1, 0, 1]]
            for k in [64, 128, 512]
        },
        by_short_long=[
            coverage(p, b, (d["64"] == i) & (d["512"] == j))
            for i in signs
            for j in signs
        ],
    )
    return ans


def main(folder):
    rows = list(addresses(folder))
    p = np.array([r[0] for r in rows])
    i = np.array([r[2] for r in rows])
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    if len(i) != 39681 or len(set(p)) != 39 or (np.diff(i) < 512).any():
        raise ValueError("parent coverage")
    b = tape[i + 511, 0] // (28 * 1440)
    parts = []
    for j in range(0, len(i), 256):
        v = tape[i[j : j + 256, None] + np.arange(512)]
        if (
            (np.diff(v[:, :, 0], axis=1) <= 0).any()
            or v[:, :, 1:].min() <= 0
            or v[:, :, 1:].max() > np.iinfo("i8").max // 64
        ):
            raise ValueError("invalid inputs")
        parts.append(compute(v[:, :, 1:]))
    d = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    out = stats(p, b, d)
    out["products"] = {
        x: stats(p[p == x], b[p == x], {k: a[p == x] for k, a in d.items()})
        for x in np.unique(p)
    }
    out["rows_sha256"] = hashlib.sha256(
        json.dumps(rows, ensure_ascii=False).encode()
    ).hexdigest()
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
