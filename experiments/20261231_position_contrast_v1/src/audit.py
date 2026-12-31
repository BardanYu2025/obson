"""Read 28 position contrasts from one unchanged representation. No neural execution."""

from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from base import norm, verify, ensure, save
from support import npfile, panel, bands, FAMILY
from cache import load, directory

REAL = ("873-A", "874-A")
ARMS = (*REAL, *(a + "-init" for a in REAL), "price")
PAIR = np.triu_indices(8, 1)


def price_vector(x):
    rel = np.log(x / 1e4) * 1e4
    rel -= rel[:, :1, :1].copy()
    width = rel[:, :, 1] - rel[:, :, 2]
    width[:, 1:] += abs(rel[:, 1:, 0] - rel[:, :-1, 3])
    scale = width.mean(1)
    y = (rel / np.where(scale > 0, scale, 1)[:, None, None].astype("f4")).astype("f4")
    return y.reshape(len(x), -1)


def facts(x):
    # Earliest and latest ties, no within-bar inference.
    h, low = x[..., 1], x[..., 2]
    a = h == h.max(-1, keepdims=True)
    b = low == low.min(-1, keepdims=True)

    def before(m, n):
        return (m.shape[-1] - 1 - m[..., ::-1].argmax(-1)) < n.argmax(-1)

    return before(a, b).astype("i1") - before(b, a).astype("i1")


def products(s):
    i, j = PAIR
    return s[:, i] * s[:, j]


def read_inputs(market, folder):
    idx, x, q, ch = panel(market, folder)
    ids, p, t = idx["eight"], idx["products"], idx["blocks"]
    ensure(ids.shape == (len(q), 8) and ids.min() >= 0 and ids.max() < q[0], "address")
    ensure((np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "duplicates")
    ensure((p[ids] != p[q, None]).all() and (p[ids] == p[ids[:, :1]]).all(), "product")
    count = np.bincount(ids.ravel(), minlength=q[0])
    ensure(
        sum(len(np.unique(ids[t == v])) for v in np.unique(t))
        == np.count_nonzero(count),
        "shared block",
    )
    scores = {k: npfile(folder / k / "rank.npz")["eight"] for k in ARMS}
    for k, z in scores.items():
        ensure(
            z.shape == ids.shape
            and np.isfinite(z).all()
            and np.max(abs(z)) <= 1 + 1e-10,
            k,
        )
    prices = norm(
        np.concatenate(
            [price_vector(x[k : k + 512]) for k in range(0, len(x), 512)]
        ).astype("f8")
    )
    for j in range(0, len(q), 256):
        sl = slice(j, j + 256)
        expected = np.einsum("nbd,nd->nb", prices[ids[sl]], prices[q[sl]])
        np.testing.assert_allclose(scores["price"][sl], expected, rtol=0, atol=1e-10)
    detail = dict(
        n=len(q),
        history=int(q[0]),
        used=int((count > 0).sum()),
        max_reuse=int(count.max()),
        complex=int(ch["complex"].sum()),
        prices_verified=ids.size,
    )
    return x, q, idx, scores, ch["complex"].astype(bool), detail


BOOK = 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1) - 1
CODES = products(BOOK)
# For each group of four addresses, the three partitions into two non-overlapping pairs.
EDGES = {k: i for i, k in enumerate(combinations(range(8), 2))}
PARTS = np.array(
    [
        [
            [EDGES[a, b], EDGES[c, d]],
            [EDGES[a, c], EDGES[b, d]],
            [EDGES[a, d], EDGES[b, c]],
        ]
        for a, b, c, d in combinations(range(8), 4)
    ]
)


def address(s):
    return np.where(np.all(s != 0, axis=1), (s > 0) @ (1 << np.arange(8)), -1)


def pair_scores(y):
    return y[:, PARTS[:, :, 0]] + y[:, PARTS[:, :, 1]]


def chart_accuracy(logits, target):
    top = logits.max(-1, keepdims=True)
    pred = top - logits <= 1e-10
    valid = target.max(-1) > target.min(-1)
    solved = np.take_along_axis(pred, target.argmax(-1)[..., None], axis=2)[
        ..., 0
    ] / pred.sum(-1)
    return (solved * valid).sum(1) / np.maximum(valid.sum(1), 1), valid.sum(1)


def bank(s, q, idx):
    hist = address(s[: q[0]])
    p = idx["products"]
    qm = address(s[q])
    use = (qm >= 0) & (abs(s[q].sum(1)) <= 4)
    plan = []
    for prod in sorted(set(p[q])):
        refs = np.flatnonzero((p[: q[0]] != prod) & (hist >= 0))
        refs = refs[np.argsort(hist[refs], kind="stable")]
        n = np.bincount(hist[refs], minlength=256)
        tests = np.flatnonzero((p[q] == prod) & use)
        if n.min() == 0:
            use[tests] = False
            continue
        plan.append((refs, n, tests))
    return plan, use


def read_all(v, q, plan):
    out = np.zeros((len(q), 28))
    for refs, n, t in plan:
        # Reduce over exact sign cells. Each of the 256 cells gets the same weight.
        cuts = np.r_[0, np.cumsum(n)[:-1]]
        for j in range(0, v.shape[1], 512):
            batch = v[:, j : j + 512]
            means = (
                np.add.reduceat(batch[refs], cuts, axis=0, dtype=np.float64)
                / n[:, None]
            )
            w = (CODES.T @ means) / 256.0
            out[t] += (batch[q[t]].astype("f8") - means.mean(0)) @ w.T
    return out


def instruments(s, x, q):
    displaced = s.copy()
    displaced[q] = np.roll(s[q], 1, axis=1)
    edges = np.log(x[:, 63::64, 3] / x[:, ::64, 0])
    return dict(
        single=s,
        joint=products(s),
        count=(s.sum(1, keepdims=True) ** 2),
        close_rule=products(np.sign(edges)),
        displaced=products(displaced),
    )


def measure(x, q, idx, c, vectors):
    s = facts(x.reshape(len(x), 8, 64, 4))
    plan, use = bank(s, q, idx)
    ensure(plan and use.any(), "no complete cross-product book")
    target = pair_scores(products(s[q]))
    result = {}

    def model(k, v):
        z = read_all(v, q, plan)
        result[k], questions = chart_accuracy(pair_scores(z), target)
        ensure((questions[use] > 0).all(), k)
        print("Verified", k, flush=True)

    for k, v in instruments(s, x, q).items():
        model(k, v)
    for k, value in vectors:
        model(k, value)
        unit = np.empty_like(value, dtype="f8")
        for start in range(0, len(value), 512):
            sl = slice(start, start + 512)
            unit[sl] = norm(value[sl].astype("f8"))
        model(k + "_unit", unit)
        del unit, value
    np.testing.assert_allclose(result["single"][use], 1 / 3, atol=1e-12)
    np.testing.assert_allclose(result["count"][use], 1 / 3, atol=1e-12)
    np.testing.assert_allclose(result["joint"][use], 1, atol=1e-12)
    meta = dict(
        reference_products=len(plan),
        min_cell=int(min(n.min() for _, n, _ in plan)),
        min_effective=float(min(256**2 / (1 / n).sum() for _, n, _ in plan)),
        complete_queries=int((address(s[q]) >= 0).sum()),
    )
    out = {}
    for key, scope in [("all", np.ones(len(c), dtype=bool)), ("complex", c)]:
        m = use & scope
        rec = dict(total=int(scope.sum()), usable=int(m.sum()), eligible=False)
        out[key] = rec
        if not m.any():
            continue
        rec["scores"] = {k: float(z[m].mean()) for k, z in result.items()}
        deltas = {}
        for a in REAL:
            if a not in result:
                continue
            for suffix in ("", "_unit"):
                for ref in (a + "-init", "price", "close_rule"):
                    refkey = ref + suffix if ref != "close_rule" else ref
                    deltas[a + suffix + "_vs_" + refkey] = (
                        result[a + suffix] - result[refkey]
                    )[m]
        blocks = idx["blocks"][m]
        if deltas:
            ensure(2 * len(deltas) == FAMILY, "family")
            rec["comparisons"] = bands(blocks, deltas)
        n = np.unique(blocks, return_counts=True)[1]
        eff = float(n.sum() ** 2 / (n @ n))
        rec.update(
            effective=eff,
            eligible=bool(
                m.sum() >= scope.sum() / 2
                and eff >= 16
                and meta["min_effective"] >= 2560
            ),
        )
    return dict(bank=meta, panels=out)


def verdict(out):
    panels = list(out["panels"].values())
    if not all(r["eligible"] for r in panels):
        return "insufficient"
    if any("comparisons" not in r for r in panels):
        return "controls_only"
    effects = [v for r in panels for v in r["comparisons"]["effects"].values()]
    ensure(len(effects) == FAMILY, "incomplete matrix")
    return (
        "specific_transfer_only"
        if all(e["up"] for e in effects)
        else "no_consistent_advantage"
    )


def execute(mode, market, folder):
    ensure(mode in ("controls", "saved"), "unknown command")
    release = verify()
    x, q, idx, z, c, meta = read_inputs(market, folder)

    def records():
        prices = np.concatenate(
            [price_vector(x[i : i + 512]) for i in range(0, len(x), 512)]
        )
        if mode == "controls":
            yield "price", prices
            return
        for k in ["price", *ARMS[:-1]]:
            v = load(folder, k, idx, z[k])
            if k == "price":
                np.testing.assert_allclose(prices, v, rtol=2e-6, atol=1e-6)
            yield k, v

    out = measure(x, q, idx, c, records())
    return dict(release=release, mode=mode, material=meta, **out, decision=verdict(out))


if __name__ == "__main__":
    mode = sys.argv[1]
    market, work, dest = map(Path, sys.argv[2:5])
    ensure(not dest.exists(), "refusing to overwrite")
    if mode == "saved":
        with directory(work, ARMS) as source:
            result = execute(mode, market, source)
    else:
        result = execute(mode, market, work)
    save(dest, result)
    print("Result", dest, result["decision"])
