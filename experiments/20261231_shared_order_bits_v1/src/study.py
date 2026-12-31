"""One training-split arithmetic audit, not an estimate of neural performance."""

import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from frames import parent_runs, forbidden, CUT
from base import ROOT, read, sha, digest, save, ensure
from bits import screen, toy

SPAN = 28 * 1440


def collect(tape, pack):
    x, by, held = parent_runs(tape)
    exc = forbidden(pack)
    panels = defaultdict(list)
    for (product, c), runs in by.items():
        for first, last in runs[1]:
            for i in range(first, last - 511, 512):
                a, b = x[i, 0], x[i + 511, 0]
                if a < CUT or any(a < y and b >= s for s, y in exc[c]):
                    continue
                u = x[i : i + 512]
                ensure(np.all(np.diff(u[:, 0]) > 0) and np.all(u[:, 1:] > 0), "prices")
                panels["other" if product in held else "later"].append(
                    (product, c, i, u)
                )
    ensure(
        {k: len(v) for k, v in panels.items()} == {"other": 2159, "later": 9901},
        "support",
    )
    return panels


def match(rows):
    groups = defaultdict(list)
    for i, (p, c, start, u) in enumerate(rows):
        groups[p, c, int(u[-1, 0]) // SPAN].append(i)
    links = []
    for (p, c, block), ids in sorted(groups.items()):
        if len(ids) < 2:
            continue
        # No directions or target prices enter the matching cost.
        first = np.stack([rows[i][-1][:128] for i in ids])
        amp = ((first[:, :, 2] - first[:, :, 3]) / first[:, :, 1]).mean(1)
        nz = (first[:, :, 4] != first[:, :, 1]).mean(1)
        time = first[:, 0, 0] % 1440

        def delta(v):
            return abs(v[:, None] - v[None, :])

        t = delta(time)
        cost = np.minimum(t, 1440 - t) / 120 + delta(np.log(amp + 1e-12)) + delta(nz)
        edges = sorted((cost[i, j], i, j) for i in range(len(ids)) for j in range(i))
        used = set()
        for _, i, j in edges:
            if i in used or j in used:
                continue
            l, r = rows[ids[i]], rows[ids[j]]
            ensure(
                l[1] == r[1]
                and (l[-1][-1, 0] < r[-1][0, 0] or r[-1][-1, 0] < l[-1][0, 0]),
                "intersection",
            )
            used.update([i, j])
            links.append([ids[i], ids[j], block])
    v = np.array(links)
    order = v[:, :2].ravel()
    ensure(len(links) > 0 and len(np.unique(order)) == len(order), "pairs")
    q = np.stack([rows[i][-1] for i in order])
    t = np.abs(q[::2, 0, 0] % 1440 - q[1::2, 0, 0] % 1440)
    return (
        q[:, :, 1:],
        np.repeat(v[:, 2], 2),
        dict(
            windows=len(rows),
            used=len(order),
            products=len({rows[i][0] for i in order}),
            pairs=len(links),
            address=digest([[rows[i][2], rows[j][2], b] for i, j, b in links]),
            clock_gap_minutes=np.quantile(np.minimum(t, 1440 - t), [0.5, 0.9]).tolist(),
        ),
    )


def decide(v):
    vals = v["rates"]
    return bool(
        v["n"] >= 500
        and v["effective"] >= 12
        and v["median_target_pairs"] >= 4
        and all(
            vals[k][1] > 0
            for k in ("added_ordered", "added_excess_net", "added_vs_omit")
        )
    )


def main(tape, pack, path):
    for f, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == h, f)
    out = dict(release=sha(ROOT / "release.json"), toy=toy(), worlds={})
    for name, rows in sorted(collect(tape, pack).items()):
        q, blocks, desc = match(rows)
        print(name, desc, flush=True)
        for d in (1, 4):
            v = screen(q, blocks, d)
            desc[str(d)] = dict(v, passed=decide(v))
        out["worlds"][name] = desc
    out["signal"] = all(
        s[d]["passed"] for s in out["worlds"].values() for d in ("1", "4")
    )
    save(path, out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
