"""Lock non-overlapping full windows, matching and interventions before scoring."""

import numpy as np

from .batches import epoch, fingerprint
from .identity import CFG, ROOT, digest, read
from .questions import coverage
from .verify import PARENTS


def scale(q):
    x = 1e4 * np.log(q / q[:, :1, :1])
    return (
        (x[:, :, 1] - x[:, :, 2]).sum(1) + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    ) / q.shape[1]


def values(data, rows):
    results = []
    for i in range(0, len(rows), 512):
        q, t = data.arrays(rows[i : i + 512])
        results.append(np.column_stack((scale(q), t)))
    return np.concatenate(results).T


def match(rows, other, a, b):
    # Each later window gets at most one earlier counterpart without replacement.
    product = np.array([r[0] for r in rows])
    prod2 = np.array([r[0] for r in other])
    out = []
    rng = np.random.default_rng(1029)
    for p in sorted(set(product) & set(prod2)):
        avail = np.flatnonzero((product == p) & (a > 0))
        for j in rng.permutation(np.flatnonzero((prod2 == p) & (b > 0))):
            if not len(avail):
                break
            dist = np.abs(np.log(a[avail] / b[j]))
            i = dist.argmin()
            if dist[i] <= np.log(CFG["log_scale_ratio"]):
                out.append((avail[i], j))
                avail = np.delete(avail, i)
    return np.array(out, dtype="i8").reshape(-1, 2)


def expected(data):
    orders = read(ROOT / "configs/orders.json")
    assert digest(orders) == PARENTS["orders"]
    seen = set()
    for seed in (873, 874):
        batches = epoch(data, seed, 0)
        assert fingerprint(batches) == orders[str(seed)][0]
        s = np.concatenate(batches)
        for i, k in enumerate(CFG["periods"]):
            trained = set(s[(s[:, 1] == 512) & (s[:, 2] == i), 0])
            assert all(r[2] in trained for r in data.full["train", k])
        for e in range(8):
            perm = epoch(data, seed, e) if e else batches
            assert fingerprint(perm) == orders[str(seed)][e]
            rows = np.concatenate(perm)
            seen.update(rows[rows[:, 1] == 512, 0].tolist())
    assert coverage(data) == read(ROOT / "configs/order-support.json")

    return seen


def design(data, prepare=False):
    seen = expected(data)
    book = {} if prepare else read(ROOT / "configs/addresses.json")
    # A one-slot shift is allowed only inside the identical valid source run.
    end = {
        u: s + n for _, _, _, _, s, n in data.runs for u in range(s, s + n - 511, 512)
    }
    stats = {}
    samples = {}
    for k in CFG["periods"]:
        tr, dv = [data.full[tag, k] for tag in ("train", "development")]
        a, ta = values(data, tr)
        b, tb = values(data, dv)
        pairs = match(tr, dv, a, b) if prepare else np.array(book[str(k)], dtype="i8")
        # Use the exact precomputed nearest-neighbour assignment on any CPU.
        assert (
            (pairs >= 0).all()
            and (pairs[:, 0] < len(tr)).all()
            and (pairs[:, 1] < len(dv)).all()
        )
        assert all(
            tr[u][0] == dv[v][0]
            and min(a[u], b[v]) > 0
            and max(a[u] / b[v], b[v] / a[u]) <= CFG["log_scale_ratio"] + 1e-12
            for u, v in pairs
        )
        i, j = pairs.T
        assert len(i) == len(set(i)) == len(set(j)) and len(i) > 128
        sample = {"pairs": pairs}
        stats[str(k)] = dict(
            train=len(tr),
            dev=len(dv),
            matched=len(i),
            products=len({tr[u][0] for u in i}),
            scale_ratio_p95=float(
                np.quantile(np.maximum(a[i] / b[j], b[j] / a[i]), 0.95)
            ),
        )
        order = np.random.default_rng([k, 71]).permutation(len(pairs))
        shifted = np.array(
            [
                m
                for m in order
                if tr[i[m]][2] + 513 <= end[tr[i[m]][2]]
                and dv[j[m]][2] + 513 <= end[dv[j[m]][2]]
                and tr[i[m]][2] + 1 not in seen
            ]
        )[: CFG["shift_windows"]]
        assert len(shifted) >= 100
        for p, tag, ticks in [(i, "train", ta), (j, "development", tb)]:
            ids = p[order]
            tick = ids[ticks[ids] > 0][: CFG["intervention_windows"]]
            assert len(tick) == CFG["intervention_windows"]
            sample["shift_" + tag] = p[shifted]
            sample["tick_" + tag] = tick
            stats[str(k)][tag + "_shift"] = len(shifted)
        samples[k] = sample
    stats["identity"] = digest(
        {str(k): {n: v.tolist() for n, v in d.items()} for k, d in samples.items()}
    )
    return samples, stats
