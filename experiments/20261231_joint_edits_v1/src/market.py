"""Training panel arithmetic. No torch imports or real weights."""

from collections import Counter
from pathlib import Path
import sys
import numpy as np
from base import ensure, save, ROOT, sha
from frames import CUT, parent_runs, forbidden


def chronology(rows):
    top = rows[:, :, 1] == rows[:, :, 1].max(1, keepdims=True)
    low = rows[:, :, 2] == rows[:, :, 2].min(1, keepdims=True)
    first_top = top.argmax(1)
    first_low = low.argmax(1)
    last_top = rows.shape[1] - 1 - top[:, ::-1].argmax(1)
    last_low = rows.shape[1] - 1 - low[:, ::-1].argmax(1)
    return (last_top < first_low).astype(int) - (last_low < first_top).astype(int)


def complexity(x):
    hi = x[:, 1].max()
    lo = x[:, 2].min()
    s = np.sign(2 * x[:, 3] - hi - lo)
    s = s[s != 0]
    return bool(4 * abs(x[-1, 3] - x[0, 0]) <= hi - lo and (s[1:] != s[:-1]).sum() >= 4)


def select(t, q):
    w = np.arange(512).reshape(4, 128)[:, :121]
    candidate = (q[w, 0] == q[w + 7, 3]) & (t[w + 7] - t[w] == 7)
    slots = w[candidate]
    rows = q[slots[:, None] + np.arange(8)]
    good = chronology(rows) != 0
    eligible = np.zeros((4, 121), bool)
    eligible[candidate] = good
    return int(candidate.any(1).sum()), w[np.arange(4), eligible.argmax(1)][
        eligible.any(1)
    ]


def size(c):
    a = list(c.values())
    return dict(
        months=len(a), effective=sum(a) ** 2 / sum(v * v for v in a) if a else 0
    )


def main(folder, pack, dest):
    tape, by, reserved = parent_runs(folder)
    exclude = forbidden(pack)
    out = {}
    for (p, c), idx in by.items():
        for i, j in idx[1]:
            for k in range(i, j - 511, 512):
                a, b = tape[k, 0], tape[k + 511, 0]
                if (
                    a < CUT <= b
                    or (p in reserved and b < CUT)
                    or any(a < y and b >= x for x, y in exclude[c])
                ):
                    continue
                panel = (
                    "early" if b < CUT else ("products" if p in reserved else "later")
                )
                t, q = tape[k : k + 512, 0], tape[k : k + 512, 1:]
                ensure(
                    np.all(np.diff(t) > 0) and q.min() > 0,
                    "minutes and positive quotes",
                )
                closed, at = select(t, q)
                for subset in ["all", "complex"] if complexity(q) else ["all"]:
                    z = out.setdefault(
                        panel + "_" + subset,
                        dict(
                            windows=0,
                            closed=0,
                            eligible=0,
                            balanced=0,
                            months=Counter(),
                            products=Counter(),
                            pairs=[0, 0, 0],
                            valid_level=0,
                            same_pair=0,
                            same_sign=0,
                            tied=0,
                        ),
                    )
                    z["windows"] += 1
                    z["closed"] += int(closed == 4)
                    if len(at) != 4:
                        continue
                    z["eligible"] += 1
                    rows = q[at[:, None] + np.arange(8)]
                    sign = chronology(rows)
                    rev = rows[:, ::-1][:, :, [3, 1, 2, 0]]
                    ensure(
                        np.array_equal(chronology(rev), -sign)
                        and np.array_equal(rows[:, 0, 0], rev[:, 0, 0]),
                        "closed edits",
                    )
                    if sign.sum() != 0:
                        continue
                    z["balanced"] += 1
                    z["months"][
                        str(np.datetime64(int(a), "m").astype("datetime64[M]"))
                    ] += 1
                    z["products"][p] += 1
                    z["pairs"][int((sign[1:] == sign[0]).argmax())] += 1
                    # Log-midpoint sign is exactly a product comparison for four pairs of integer quotes.
                    m = rows[:, :, [1, 2]].astype(object).reshape(4, 2, 8).prod(-1)
                    approx = (m[:, 0] > m[:, 1]).astype(int) - (
                        m[:, 0] < m[:, 1]
                    ).astype(int)
                    z["tied"] += int(np.count_nonzero(approx == 0))
                    z["same_sign"] += int((approx == sign).sum())
                    z["valid_level"] += int((approx != 0).all())
                    z["same_pair"] += int(
                        np.array_equal(approx, sign) or np.array_equal(approx, -sign)
                    )
    for d in out.values():
        d.update(size(d.pop("months")))
        d["nproducts"] = len(d["products"])
    save(dest, dict(panels=out, release=sha(ROOT / "release.json")))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
