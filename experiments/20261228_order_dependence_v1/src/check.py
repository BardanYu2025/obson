"""One descriptive matched control after the shortcut audit."""

from collections import defaultdict, Counter
import json
import sys
import hashlib

import numpy as np

from orbit import addresses, BLOCK, cuts, change, digest, evidence, require, ROOT

CUTOFF = int(np.datetime64("2020-01-01", "m").astype(int))


def pairs(items):
    last = -1
    pending = None
    for item in sorted(items):
        finish, start, _, address = item
        if start <= last:
            continue
        last = finish
        if pending is None:
            pending = address
        else:
            yield pending, address
            pending = None


def response(q):
    r = change(q, cuts(q))
    # Only the displayed prices, no time.
    v = np.log(q[:, 1:] / r[:, 1:]).ravel()
    return v / np.linalg.norm(v)


def panel(tape, rows, n, expected, rng):
    k = n // 4
    groups = defaultdict(list)
    count = 0

    def windows(t):
        return tape[t + 512 - n : t + 512 - n + k], tape[t + 512 - k : t + 512]

    for p, c, t in rows:
        a, b = windows(t)
        if evidence(a) is None or evidence(b) is None:
            continue
        count += 1
        start, finish = map(int, tape[[t, t + 511], 0])
        if start // BLOCK == finish // BLOCK:
            groups[p, finish // BLOCK].append((finish, start, c, t))
    require(count == expected)
    products, blocks, first, second, signals = [], [], [], [], []
    for (pr, block), items in sorted(groups.items()):
        for i, j in pairs(items):
            a, b = windows(i)
            c, d = windows(j)
            x, y, u, v = [evidence(q)[0] for q in (a, b, c, d)]
            signals.append([0.5 + (x * y + u * v) / 4, 0.5 + (x * v + u * y) / 4])
            first.append((response(a) - response(c)) / 2)
            second.append((response(b) - response(d)) / 2)
            products.append(pr)
            blocks.append(block)
    return evaluate(
        np.array(products),
        np.array(blocks),
        np.array(signals),
        np.array(first),
        np.array(second),
        rng,
    )


def support(p, b):
    n = np.array(list(Counter(b).values()), dtype=float)
    eff = float(n.sum() ** 2 / (n @ n)) if len(n) else 0.0
    return dict(
        pairs=len(p),
        products=len(set(p)),
        blocks=len(n),
        effective=eff,
        enough=bool(len(p) >= 100 and len(set(p)) >= 12 and eff >= 16),
    )


def weights(b, rng):
    ids, ix = np.unique(b, return_inverse=True)
    draws = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=2000)
    w = np.vstack((np.ones(len(b)), draws[:, ix]))
    return w / w.sum(1, keepdims=True)


def evaluate(p, b, s, a, c, rng):
    old = b * BLOCK < CUTOFF
    out = dict(
        all=support(p, b), early=support(p[old], b[old]), late=support(p[~old], b[~old])
    )
    if not all(out[k]["pairs"] for k in ("early", "late")):
        return dict(**out, candidate=False)
    delta = s[:, 0] - s[:, 1]
    sample = weights(b, rng) @ delta
    out["simple"] = {
        name: dict(
            real=float(s[:, 0, i].mean()),
            swapped=float(s[:, 1, i].mean()),
            delta=float(sample[0, i]),
            ci=np.quantile(sample[1:, i], [0.025, 0.975]).tolist(),
        )
        for i, name in enumerate(["seam", "range_first", "mean_first"])
    }
    # <a b^T, c d^T> = <a,c> <b,d>, bootstrap with whole calendar blocks.
    gram = (a[old] @ a[~old].T) * (c[old] @ c[~old].T)
    h = weights(b[old], rng)
    k = weights(b[~old], rng)
    theta = np.einsum("ij,ij->i", h @ gram, k)
    m = a[old].T @ c[old] / old.sum()
    n = a[~old].T @ c[~old] / (~old).sum()
    require(np.isclose(theta[0], np.sum(m * n), rtol=1e-10, atol=1e-14))
    size = np.linalg.norm(m) * np.linalg.norm(n)
    ci = np.quantile(theta[1:], [0.025, 0.975]).tolist()
    out["path"] = dict(
        inner=float(theta[0]),
        cosine=float(theta[0] / size) if size > 0 else None,
        ci=ci,
    )
    out["candidate"] = bool(
        out["early"]["enough"] and out["late"]["enough"] and ci[0] > 0
    )
    return out


if __name__ == "__main__":
    for key, value in json.loads((ROOT / "release.json").read_text())["files"].items():
        require(digest(ROOT / key) == value)
    folder = sys.argv[1]
    from pathlib import Path

    rows = addresses(Path(folder))
    require(
        hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
        == "0e86b480dee1229cea692090da44fc9ccdd80f9b55464fe97cab1df87043e2e9"
    )
    tape = np.memmap(Path(folder) / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    rng = np.random.default_rng(36821)
    print(
        json.dumps(
            {
                str(n): panel(tape, rows, n, count, rng)
                for n, count in [(64, 4669), (128, 6810), (512, 2800)]
            },
            indent=2,
            allow_nan=False,
        )
    )
