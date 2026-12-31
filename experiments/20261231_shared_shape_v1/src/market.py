"""Training panel arithmetic. No torch imports or real weights."""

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
                out.setdefault(panel, []).append(
                    describe(
                        q, p, str(np.datetime64(int(a), "m").astype("datetime64[M]"))
                    )
                )
    save(
        dest,
        dict(
            release=sha(ROOT / "release.json"),
            panels={name: survey(rows) for name, rows in out.items()},
        ),
    )


def describe(q, p, month):
    bars = q.reshape(4, 128, 4)
    ans = chronology(bars)
    info = dict(p=p, month=month, complex=complexity(q), ambiguous=0 in ans)
    if 0 in ans or ans.sum() != 0:
        return info
    c = np.log(bars.astype(float))
    oc = c[:, :, [0, 3]]
    mid = c[:, :, [1, 2]].mean(2)
    body = np.stack(
        [
            bars[:, :, 0],
            bars[:, :, [0, 3]].max(-1),
            bars[:, :, [0, 3]].min(-1),
            bars[:, :, 3],
        ],
        -1,
    )
    f = oc.mean(-1)
    info.update(
        key=int((ans[1:] == ans[0]).argmax()),
        sign=int(ans[0]),
        oracle=ans,
        midpoint=np.sign(mid[:, :64].mean(-1) - mid[:, 64:].mean(-1)),
        trend=f[:, :64].mean(-1) - f[:, 64:].mean(-1),
        move=oc[:, -1, 1] - oc[:, 0, 0],
        body=chronology(body),
        spread=c[:, :, 1].max(1) - c[:, :, 2].min(1),
        raw=(c - c[0, 0, 0]).reshape(-1),
        local=(f - f.mean(-1, keepdims=True)).reshape(-1),
    )
    return info


def survey(rows):
    eligible = [r for r in rows if "key" in r]
    out = dict(
        total=len(rows),
        eligible=len(eligible),
        ambiguous=sum(r["ambiguous"] for r in rows),
    )
    for name, group in [
        ("all", eligible),
        ("complex", [r for r in eligible if r["complex"]]),
    ]:
        pool = {(k, s): [] for k in range(3) for s in (-1, 1)}
        for r in group:
            pool[r["key"], r["sign"]].append(r)
        # Every pair of episodes consumes exactly three of each signed class.
        g = np.random.default_rng(85713)
        for v in pool.values():
            g.shuffle(v)
        count = {str(k): len(v) for k, v in pool.items()}
        n = 2 * (min(count.values()) // 3)
        z = dict(support=count, episodes=n, used=n * 9)
        out[name] = z
        if n == 0:
            continue
        episodes = []
        for _ in range(n // 2):
            orient = g.choice([-1, 1], 3)
            for sign in (1, -1):
                episodes.append(
                    [
                        [pool[k, int(sign * d * orient[k])].pop() for k in range(3)]
                        for d in [1, 1, -1]
                    ]
                )
        used = [a for episode in episodes for line in episode for a in line]
        ensure(len(set(map(id, used))) == len(used), "reuse")
        z.update(
            products=len(set(r["p"] for r in used)),
            months=len(set(r["month"] for r in used)),
        )
        z["scores"] = {}
        for field in (
            "oracle",
            "raw",
            "midpoint",
            "trend",
            "move",
            "body",
            "local",
            "spread",
        ):
            data = np.stack([a[field] for a in used]).reshape(n, 3, 3, -1)
            if field in ("body", "oracle", "midpoint"):
                i, j = np.triu_indices(4, 1)
                data = data[..., i] * data[..., j]
            v = data / np.maximum(1e-16, np.linalg.norm(data, axis=-1, keepdims=True))
            score = v[:, 1:] @ v[:, :1].swapaxes(-1, -2)
            scores = (
                {"direct": score, "abs": abs(score)}
                if field in ("raw", "trend", "move", "local")
                else {"direct": score}
            )
            for mode, u in scores.items():
                hit = np.isclose(u, u.max(-1, keepdims=True), rtol=0, atol=1e-12)
                cred = (hit / hit.sum(-1, keepdims=True)).diagonal(axis1=-1, axis2=-2)
                # Candidate position counts and correct answers exactly balanced.
                z["scores"][field + "_" + mode] = dict(
                    avg=float(cred.mean()),
                    same=float(cred[:, 0].mean()),
                    opposite=float(cred[:, 1].mean()),
                    ties=float((hit.sum(-1) > 1).mean()),
                )
        ensure(z["scores"]["oracle_direct"]["avg"] == 1, "invalid answer key")
    return out


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
