"""Natural matched questions. Filters depend on metadata only."""

import numpy as np
from base import ensure, quiet, digest
from recall import notes, witness, norm, rowdot


def batch(w):
    rng = np.random.default_rng(21302)
    days = 28 * 1440
    start = int(np.datetime64("2021-04-01", "m").astype(int))
    block = (w.end - start) // days
    qrows = []
    refs = []
    for prod in np.unique(w.p[w.m :]):
        for b in np.unique(block[w.m :]):
            q = np.flatnonzero(
                (w.p == prod) & (block == b) & (np.arange(len(w.p)) >= w.m)
            )
            # Pair consecutive random queries in the same block, no condition on prices.
            q = rng.permutation(q)[: (len(q) // 2) * 2].reshape(-1, 2)
            if not len(q):
                continue
            candidates = [
                u
                for u in np.unique(w.p[: w.m])
                if u != prod and (w.p[: w.m] == u).sum() >= 2
            ]
            for pair in q:
                qrows.append(pair)
                # One pair per query pair. Same candidate product, no duplicate.
                p = rng.choice(candidates)
                refs.append(
                    rng.choice(np.flatnonzero(w.p[: w.m] == p), size=2, replace=False)
                )
    q, h = np.asarray(qrows), np.asarray(refs)
    a, b = q.T
    i, j = h.T
    ensure((w.p[a] == w.p[b]).all() and (block[a] == block[b]).all(), "query metadata")
    ensure((w.p[i] == w.p[j]).all() and (w.p[i] != w.p[a]).all(), "candidate metadata")
    ensure((w.end[h].max(1) < w.start[q].min(1)).all(), "causality")
    ensure(len(np.unique(q)) == q.size and (i != j).all(), "reuse")
    return q, h, block[a]


def decide(v):
    return np.where(abs(v) < 1e-12, 0, np.sign(v)).astype(int)


def both(x, q, h):
    return np.column_stack([rowdot(x[k], x[h[:, 0]] - x[h[:, 1]]) for k in q.T])


def pairs(w):
    q, h, blocks = batch(w)
    odd = w.a[:, ::2, 1:3]
    x = notes(odd)
    facts = witness(w.a[:, 1::2, ::3])
    level = norm(np.log(odd / odd[:, :1, :]).mean(2))
    amp = np.ptp(np.log(odd), axis=(1, 2))
    score = both(x, q, h)
    correction = (rowdot(x[h[:, 0]], x[h[:, 0]]) - rowdot(x[h[:, 1]], x[h[:, 1]]))[
        :, None
    ] / 2
    energy = (amp[h[:, 0]] - amp[h[:, 1]])[:, None]
    order = np.random.default_rng(21303).permutation(odd.shape[1])
    xp = notes(odd[:, order])
    methods = dict(
        recall=score - correction,
        levels=both(level, q, h)
        - (
            rowdot(level[h[:, 0]], level[h[:, 0]])
            - rowdot(level[h[:, 1]], level[h[:, 1]])
        )[:, None]
        / 2,
        only_candidate=np.broadcast_to(energy, q.shape),
        permuted=both(xp, q, h)
        - (rowdot(xp[h[:, 0]], xp[h[:, 0]]) - rowdot(xp[h[:, 1]], xp[h[:, 1]]))[:, None]
        / 2,
    )
    recent = odd.copy()
    recent[:, :128] = odd[:, 128:129]
    late = notes(recent)
    methods["recent"] = (
        both(late, q, h)
        - (rowdot(late[h[:, 0]], late[h[:, 0]]) - rowdot(late[h[:, 1]], late[h[:, 1]]))[
            :, None
        ]
        / 2
    )
    prices = np.log(w.a / w.a[:, :1, :1]).reshape(len(w.a), -1)
    methods["all_quotes"] = both(norm(prices), q, h)
    for k in ("recall", "levels"):
        ensure(np.isfinite(methods[k]).all(), "finite")
    result = {
        "rows_used": q.size,
        "pairs": len(q),
        "unique_refs": len(np.unique(h)),
        "address_hash": digest([q.tolist(), h.tolist()]),
    }
    disp = {}
    scenes = quiet(w.a)[q]
    for name, mask in [
        ("shared", q[:, 0] < w.m + w.n),
        ("reserved", q[:, 0] >= w.m + w.n),
    ]:
        ensure(
            (
                mask
                == (q[:, 1] < w.m + w.n if name == "shared" else q[:, 1] >= w.m + w.n)
            ).all(),
            "cohort",
        )
        result[name] = dict(
            n=int(mask.sum()),
            products=len(np.unique(w.p[q[mask]])),
            any_complex=int(scenes[mask].any(1).sum()),
        )
        for fact, v in facts.items():
            d = decide(both(v, q, h))
            prod = d[:, 0] * d[:, 1]
            item = result[name][fact] = {
                "undetermined": int((mask & (prod == 0)).sum())
            }
            for key, j in [("switch", -1), ("keep", 1)]:
                take = mask & (prod == j)
                rec = item[key] = {
                    "n": int(take.sum()),
                    "any_complex": int((take & scenes.any(1)).sum()),
                }
                for label, s in methods.items():
                    sign = decide(s)
                    both_ok = (sign == d).all(1)
                    rec[label] = dict(
                        both=int((both_ok & take).sum()),
                        single=int((sign[take] == d[take]).sum()),
                        ties=int((sign[take] == 0).sum()),
                    )
                if fact == "order" and name == "shared":
                    disp[key] = (
                        blocks[take],
                        {
                            k: (
                                (decide(methods["recall"]) == d).all(1).astype(float)
                                - (decide(methods[k]) == d).all(1)
                            )[take]
                            * 100
                            for k in ["levels", "recent"]
                        },
                    )
    return result, disp
