"""Ask after storage. Only cached eight-way scores, no fitted model or re-encoding."""

from pathlib import Path
from itertools import combinations
import sys
import numpy as np

from base import ensure, save, norm, verify
from support import panel, npfile, bands, FAMILY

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


def credit(z):
    return 0.5 + 0.5 * np.where(np.abs(z) > 1e-12, np.sign(z), 0)


def contrasts(reference):
    # (charts, 8 older charts, 8 local facts) -> signed average over each of four cells.
    i, j = PAIR
    a, b = reference[:, :, i], reference[:, :, j]
    m = np.stack(
        [(a == u) & (b == v) for u, v in [(1, 1), (1, -1), (-1, 1), (-1, -1)]], axis=-1
    )
    n = m.sum(1, keepdims=True)
    valid = (n[:, 0] > 0).all(-1)
    h = np.asarray([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]], dtype=float) / 4
    w = (m / np.maximum(n, 1)) @ h.T
    w *= valid[:, None, :, None]
    ensure(np.max(np.abs(w.sum(1))) < 1e-12, "contrast centering")
    return valid, w


def paired_hits(truth, prediction):
    # Uniform distinct questions within each side, and equal side weight.
    hits = credit(truth * prediction)
    means, same, sizes = [], [], []
    for side in [1, -1]:
        mask = truth == side
        n = mask.sum(1)
        sizes.append(n)
        h = hits * mask
        s = h.sum(1)
        means.append(s / np.maximum(n, 1))
        same.append((s * s - (h * h).sum(1)) / np.maximum(n * (n - 1), 1))
    return np.minimum(*sizes) >= 2, dict(
        switch=means[0] * means[1],
        keep=(same[0] + same[1]) / 2,
        balanced=(means[0] + means[1]) / 2,
    )


def score_rows(w, z):
    a, b, g = np.einsum("nkpv,nk->vnp", w, z)
    return dict(
        direct=g,
        combined=np.where(
            (abs(a) > 1e-12) & (abs(b) > 1e-12), np.sign(a) * np.sign(b), 0.0
        ),
        first=a,
        second=b,
    )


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


def synthetic_scores(s, p, q, ids, x):
    # Known injected information. Never candidates for promotion.
    def dot(v):
        return np.einsum("ni,nki->nk", v[q].astype(float), v[ids])

    r = np.log(x[:, :, 1].max(1) / x[:, :, 2].min(1))
    return dict(
        additive=dot(s),
        joint=dot(p),
        amplitude=r[ids],
        count=dot(s.sum(1, keepdims=True) ** 2),
        wrong_address=np.einsum(
            "ni,nki->nk", np.roll(s[q], 1, axis=1).astype(float), s[ids]
        ),
    )


def average(xs, select):
    return {k: float(a[select].mean()) for k, a in xs.items()}


def local_questions(s, p, q, idx, scores, complex_mask):
    ids = idx["eight"]
    available, w = contrasts(s[ids])
    truth = p[q] * available
    n = (truth != 0).sum(1)
    ok, _ = paired_hits(truth, truth)
    rank = np.linalg.matrix_rank(w[:, :, :, 2], tol=1e-10)
    ensure((rank <= 7).all(), "rank")
    stats = {}
    for k, z in scores.items():
        pred = score_rows(w, z)
        for key in ["direct", "combined"]:
            stats[k + "_" + key] = paired_hits(truth, pred[key])[1]
        i, j = PAIR
        f = 0.5 * (
            credit(s[q][:, i] * pred["first"]) + credit(s[q][:, j] * pred["second"])
        )
        stats[k + "_direct"]["leg"] = (f * (truth != 0)).sum(1) / np.maximum(n, 1)
    out = {}
    for key, mask in [("all", np.ones(len(q), bool)), ("complex", complex_mask)]:
        take = ok & mask
        total = int(mask.sum())
        row = dict(
            windows=total,
            explicit=int((p[q][mask] != 0).sum()),
            four_cells=int((truth[mask] != 0).sum()),
            usable=int(take.sum()),
            used_questions=int(n[take].sum()),
        )
        out[key] = row
        if not take.any():
            row["eligible"] = False
            continue
        row.update(
            mean_rank=float(rank[take].mean()),
            more_questions_than_rank=int((n[take] > rank[take]).sum()),
            products=len(np.unique(idx["products"][q[take]])),
            scores={k: average(v, take) for k, v in stats.items()},
        )
        differences = {}
        for a in REAL:
            for metric in ["switch", "keep"]:
                d, c, i, r = [
                    stats[k][metric][take]
                    for k in [
                        a + "_direct",
                        a + "_combined",
                        a + "-init_direct",
                        "price_direct",
                    ]
                ]
                for name, v in [
                    ("direct_coin", d - 0.25),
                    ("direct_init", d - i),
                    ("direct_price", d - r),
                    ("combined_coin", c - 0.25),
                    ("combined_direct", c - d),
                ]:
                    differences[a + "_" + metric + "_" + name] = v
        block = bands(idx["blocks"][take], differences)
        row.update(
            block=block,
            eligible=bool(take.sum() >= 0.5 * total and block["effective"] >= 16),
        )
    return out


def common(ids):
    # Query pairs that were actually compared with the same two histories.
    i, j = PAIR
    order = np.argsort(ids, axis=1)
    rows = np.arange(len(ids))[:, None]
    a, b = order[:, i], order[:, j]
    lo, hi = ids[rows, a], ids[rows, b]
    key = (lo.astype("i8") * (int(ids.max()) + 1) + hi).ravel()
    ix = np.argsort(key, kind="stable")
    edge = key[ix]
    spans = np.r_[0, np.flatnonzero(edge[1:] != edge[:-1]) + 1, len(ix)]
    u, v = [], []
    for start, end in zip(spans[:-1], spans[1:], strict=True):
        if end > start + 1:
            for k, low in combinations(ix[start:end], 2):
                u.append(k)
                v.append(low)
    u, v = np.asarray(u, dtype="i8"), np.asarray(v, dtype="i8")
    ensure((u // len(i) != v // len(i)).all(), "identical query")
    return (
        u // len(i),
        v // len(i),
        lo.ravel()[u],
        hi.ravel()[u],
        a.ravel()[u],
        b.ravel()[u],
        a.ravel()[v],
        b.ravel()[v],
    )


def changed_query(s, p, q, idx, scores, complex_mask):
    # Descriptive natural 2x2 comparisons. Same questions, no fitted readout.
    h, k, left, right, i, j, u, v = common(idx["eight"])
    ensure((idx["blocks"][h] == idx["blocks"][k]).all(), "block")
    out = dict(
        rectangles=len(h),
        queries=len(np.unique(np.r_[h, k])),
        same_product_queries=int(
            (idx["products"][q[h]] == idx["products"][q[k]]).sum()
        ),
    )
    for name, f in [("single", s), ("relation", p)]:
        side = f[left]
        valid = side * f[right] == -1
        a, b = side * f[q[h]] * valid, side * f[q[k]] * valid
        data = {}
        for key, mask in [
            ("all", np.ones(len(h), bool)),
            ("both_complex", complex_mask[h] & complex_mask[k]),
        ]:
            for tag, y in [("switch", -1), ("keep", 1)]:
                take = (a * b == y) & mask[:, None]
                m, r = np.nonzero(take)
                row = dict(questions=len(m), rectangles=len(np.unique(m)), scores={})
                data[key + "_" + tag] = row
                if not len(m):
                    continue
                group, cc = np.unique(m, return_counts=True)

                def mean(values):
                    return float(
                        np.mean(
                            np.bincount(m, weights=values, minlength=len(h))[group] / cc
                        )
                    )

                for arm, z in scores.items():
                    d = z[h, i] - z[h, j]
                    e = z[k, u] - z[k, v]
                    wins = credit(a[m, r] * d[m]) * credit(b[m, r] * e[m])
                    entry = dict(both=mean(wins))
                    if y == -1:
                        entry["centered"] = mean(credit(a[m, r] * (d[m] - e[m])))
                    row["scores"][arm] = entry
        out[name] = data
    return out


def decide(local):
    if not all(x["eligible"] for x in local.values()):
        return "insufficient"
    tests = [
        (key, d) for x in local.values() for key, d in x["block"]["effects"].items()
    ]
    ensure(len(tests) == FAMILY, "family")
    if all(d["up"] for k, d in tests if "_direct_" in k):
        return "direct_signal"
    if all(d["up"] for k, d in tests if "_combined_" in k):
        return "composition_only_candidate"
    return "no_joint_signal_established"


def run(market, folder):
    release = verify()
    x, q, idx, z, c, meta = read_inputs(market, folder)
    s = facts(x.reshape(len(x), 8, 64, 4))
    p = products(s)
    z.update(synthetic_scores(s, p, q, idx["eight"], x))
    local = local_questions(s, p, q, idx, z, c)
    return dict(
        release=release,
        material=meta,
        post_storage=local,
        shared=changed_query(s, p, q, idx, z, c),
        decision=decide(local),
    )


if __name__ == "__main__":
    save(Path(sys.argv[3]), run(*map(Path, sys.argv[1:3])))
