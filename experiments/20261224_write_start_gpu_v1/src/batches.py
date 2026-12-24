"""Each update contains at least one full sample. Rows: start, length, period index."""

import numpy as np
from .identity import ROOT, CFG, read, digest


def epoch(data, seed, e):
    rows = []
    for k, period in enumerate(CFG["periods"]):
        j = 0
        for u, n in data.training[period]:
            if n < 512:
                rows.append((u, n, k))
                continue
            ends = {512, n, *range(512 + 64 * e, n + 1, 512)}
            rows.extend((u + h - 512, 512, k) for h in sorted(ends))
            rows.append((u, CFG["start_lengths"][(j + e) % 8], k))
            j += 1
    a = np.array(rows, dtype=np.int64)
    rng = np.random.default_rng([seed, e, 752])
    a = a[rng.permutation(len(a))]
    widths = 1 << np.ceil(np.log2(a[:, 1])).astype(int)
    expected = read(ROOT / "configs/coverage.json")["epochs"][e]
    assert (
        int(widths.sum()) == expected["padded"]
        and int(a[:, 1].sum()) == expected["valid"]
    )
    steps = expected["steps"]
    full = np.where(a[:, 1] == 512)[0][:steps]
    assert len(full) == steps
    other = np.ones(len(a), bool)
    other[full] = False
    ix = np.flatnonzero(other)
    ix = ix[np.argsort(-widths[ix], kind="stable")]
    avail = CFG["tokens"] - 512
    pos = np.cumsum(widths[ix])
    assert ((pos - widths[ix]) // avail == (pos - 1) // avail).all()
    cuts = np.searchsorted(pos, np.arange(steps + 1) * avail, side="right")
    assert cuts[-1] == len(ix)
    order = []
    for i in rng.permutation(steps):
        ids = ix[cuts[i] : cuts[i + 1]]
        batch = np.concatenate([full[i : i + 1], ids])
        # Sort by length to keep equal bucket widths contiguous.
        order.append(a[batch])
    return order


def fingerprint(order):
    import hashlib

    h = hashlib.sha256()
    h.update(np.array([len(o) for o in order], dtype="<i8").tobytes())
    for o in order:
        h.update(o.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


def verify_schedule(data):
    info = {
        str(seed): [fingerprint(epoch(data, seed, e)) for e in range(8)]
        for seed in CFG["seeds"]
    }
    if info != read(ROOT / "configs/orders.json"):
        raise ValueError("schedule mismatch")
    return digest(info)


def chunks(tape, rows, budget):
    widths = 1 << np.ceil(np.log2(rows[:, 1])).astype(int)
    for w in sorted(set(widths.tolist()), reverse=True):
        sub = rows[widths == w]
        cap = min(budget // w, budget // 256)
        for b in range(0, len(sub), cap):
            r = sub[b : b + cap]
            offset = np.arange(w)[None, :] + r[:, 1, None] - w
            ix = r[:, 0, None] + np.maximum(0, offset)
            yield tape[ix, 1:] / 1e4, r[:, 1], r[:, 2]
