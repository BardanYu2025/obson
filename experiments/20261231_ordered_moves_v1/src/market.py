"""Only real historical training prices. Direct arithmetic, no learned representations."""

from collections import defaultdict
import sys
from pathlib import Path
import numpy as np
from frames import parent_runs, forbidden, CUT
from base import read, save, ensure, sha, ROOT, digest
from contrast import calibrate, contrast, features, law, log_path, score, triple

LAGS = (1, 2, 4, 8, 16, 32)
NEW = (3, 6, 12, 24, 48)
SPAN = 28 * 1440


def repeated(x):
    high = x[:, :, 1].max(1)
    low = x[:, :, 2].min(1)
    s = np.sign(2 * x[:, :, 3] - high[:, None] - low[:, None])
    return (4 * abs(x[:, -1, 3] - x[:, 0, 0]) <= high - low) & np.asarray(
        [np.count_nonzero(np.diff(row[row != 0])) >= 4 for row in s]
    )


def make(rows, mask):
    # Each side is two windows from one product. Across sides use different products.
    # No common times across sides. Each row at most once in this panel.
    pool = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(mask):
        x, b, p = rows[i]
        pool[int(b) // SPAN][p].append(int(i))
    r = np.random.default_rng(50263)
    out = []
    for block, per in sorted(pool.items()):
        pairs = []
        for p, v in sorted(per.items()):
            a = r.permutation(v)
            for i, j in zip(a[::2], a[1::2]):
                pairs.append((p, int(i), int(j)))
        r.shuffle(pairs)
        while len(pairs) > 1:
            p, a, b = pairs.pop()
            for k, (other, c, d) in enumerate(pairs):
                if other != p and all(
                    rows[i][1] < rows[j][0][0, 0] or rows[j][1] < rows[i][0][0, 0]
                    for i in (a, b)
                    for j in (c, d)
                ):
                    out.append([a, b, c, d, block])
                    pairs.pop(k)
                    break
    return np.asarray(out, dtype=np.int64).reshape(-1, 5)


def report(rows, stats):
    x = np.stack([r[0][:, 1:] for r in rows])
    panels = {}
    for subset, mask in [("all", np.ones(len(x), bool)), ("repeat", repeated(x))]:
        tab = make(rows, mask)
        ensure(len(tab) > 0 and np.unique(tab[:, :4]).size == len(tab) * 4, "reuse")
        addr = tab[:, :4].ravel()
        stages = []
        target = []
        for start in range(0, len(addr), 128):
            q = x[addr[start : start + 128]]
            stages.append(features(q, LAGS, stats))
            target.append(triple(q, NEW))
        answers = contrast(np.concatenate(target))
        metrics = {
            k: score(np.concatenate([v[k] for v in stages]), answers).tolist()
            for k in stages[0]
        }
        panels[subset] = dict(
            eligible=int(mask.sum()),
            used=len(addr),
            products=len(set(rows[j][2] for j in addr)),
            scores=metrics,
            block=tab[:, 4].tolist(),
            address=digest(tab.tolist()),
        )
    return panels


def main(tape, pack, target):
    for file, v in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / file) == v, file)
    x, by, reserved = parent_runs(tape)
    exc = forbidden(pack)
    panels = {}
    for (p, c), runs in by.items():
        for i, j in runs[1]:
            for k in range(i, j - 511, 512):
                a, b = x[k, 0], x[k + 511, 0]
                if (
                    a < CUT <= b
                    or (b < CUT and p in reserved)
                    or any(a < y and b >= u for u, y in exc[c])
                ):
                    continue
                name = "early" if b < CUT else ("other" if p in reserved else "later")
                panels.setdefault(name, []).append((x[k : k + 512, :], b, p))
    ensure(
        {k: len(v) for k, v in panels.items()}
        == dict(early=15621, later=9901, other=2159),
        "panels",
    )
    first = panels["early"]
    values = []
    for i in range(0, len(first), 128):
        q = np.stack([v[0][:, 1:] for v in first[i : i + 128]])
        values.append(law(log_path(q)[..., 3], LAGS))
    stats = calibrate({k: np.concatenate([a[k] for a in values]) for k in values[0]})
    save(
        target,
        dict(
            release=sha(ROOT / "release.json"),
            panels={k: report(panels[k], stats) for k in ("later", "other")},
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
