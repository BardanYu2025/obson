from itertools import product, combinations
import numpy as np
from audit import (
    facts,
    contrasts,
    paired_hits,
    score_rows,
    common,
    products,
    changed_query,
    local_questions,
    decide,
)


def test_order():
    v = np.asarray(
        [
            [[2, 6, 2, 2], [3, 5, 1, 4], [3, 5, 2, 4]],
            [[2, 4, 2, 2], [3, 6, 1, 4], [3, 5, 2, 4]],
            [[2, 6, 2, 2], [3, 5, 1, 4], [3, 6, 2, 4]],
        ]
    )
    assert facts(v).tolist() == [1, 0, 0]
    assert facts(v[:, ::-1]).tolist() == [-1, 0, 0]


def test_walsh():
    s = np.array(list(product([1, -1], repeat=3)))
    ok, w = contrasts(np.tile(s[:, [0, 1, 2, 1, 2, 1, 2, 0]][None], (1, 1, 1)))
    assert ok[0, 0] and not ok[0, 6]
    for a, b in product([1, -1], repeat=2):
        scores = 2 + a * s[:, 0] + b * s[:, 1]
        for inter in [0, 1]:
            r = score_rows(w, (scores + inter * a * b * s[:, 0] * s[:, 1])[None])
            assert r["direct"][0, 0] == inter * a * b
            assert r["combined"][0, 0] == a * b
            assert r["direct"][0, 6] == 0


def test_paired():
    y = np.array([[1, 1, -1, -1, 0], [1, 1, 1, -1, 0]])
    for p, sw, ke in [(y, 1, 1), (np.ones_like(y), 0, 0.5), (y * 0, 0.25, 0.25)]:
        ok, m = paired_hits(y, p)
        assert ok.tolist() == [True, False]
        assert m["switch"][0] == sw and m["keep"][0] == ke
    _, m = paired_hits(y, np.array([[1, 0, 1, -1, 0], [0] * 5]))
    assert m["switch"][0] == 0.375 and m["keep"][0] == 0.25


def test_rectangles():
    ids = np.array(
        [np.arange(8), [6, 1, 5, 2, 3, 8, 9, 0], [6, 9, 10, 11, 12, 13, 14, 15]]
    )
    h, k, left, r, i, j, u, v = common(ids)
    assert sorted(zip(h, k, left, r)) == [
        (a, b, x, y)
        for a, b in combinations(range(3), 2)
        for x, y in combinations(sorted(set(ids[a]) & set(ids[b])), 2)
    ]
    for a, b, c in [(h, i, j), (k, u, v)]:
        assert np.array_equal(ids[a, b], left) and np.array_equal(ids[a, c], r)


def test_synthetic_population():
    rng = np.random.default_rng(32)
    q = np.arange(100, 220)
    ids = np.stack([rng.choice(100, 8, replace=False) for _ in q])
    s = rng.choice([-1, 1], (220, 8))
    p = products(s)
    z = np.einsum("ni,nki->nk", s[q], s[ids])
    idx = {"blocks": np.zeros(len(q), int), "products": np.arange(220), "eight": ids}
    c = np.arange(len(q)) % 2 == 0
    alt = np.arange(100, dtype=float)[ids]
    scores = {k: z for k in ["873-A", "874-A", "873-A-init", "874-A-init", "price"]}
    local = local_questions(s, p, q, idx, scores, c)
    assert decide(local) == "insufficient"
    m = changed_query(
        s, p, q, idx, {"z": z, "fixed": alt, "mixed": z + alt + q[:, None]}, c
    )
    for k in ["single", "relation"]:
        r = m[k]["all_switch"]["scores"]
        assert r["fixed"]["centered"] == 0.5 and r["fixed"]["both"] == 0
        assert r["mixed"]["centered"] == r["z"]["centered"]


def test_location_blind_and_pair_ambiguity():
    s = np.array([[1, -1, 1, -1, 1, -1, 1, -1], [1, 1, -1, -1, 1, -1, 1, -1]])
    assert s.sum(1)[0] == s.sum(1)[1] and products(s)[0, 0] != products(s)[1, 0]
    assert np.array_equal(products(-s), products(s))


def test_unmatched_nuisance():
    # An unasked single fact happens to equal the product in this reference book.
    a, b = np.array(list(product([1, -1], repeat=2))).T
    r = np.stack([a, b, a * b, a, b, a, b, a], axis=-1)
    _, w = contrasts(r[None])
    assert score_rows(w, r[None, :, 2])["direct"][0, 0] == 1
