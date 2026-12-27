"""Synthetic, non-market checks of independent generalization and full retrieval."""

import numpy as np
from src import blind, standalone as prior, heldout


def test_no_metadata_and_reference_labels_used_only_for_scoring():
    rng = np.random.default_rng(98)
    a = rng.normal(size=(32, 12))
    b = rng.normal(size=(25, 12))
    sim = blind.all_cosine(a, prior.unit(b))
    np.testing.assert_allclose(sim, prior.unit(a) @ prior.unit(b).T)
    # Intentional ties, no cross-class pairs on row zero.
    sim = np.round(sim, 1)
    y = np.resize([-1, 1], len(a))
    r = np.resize([-1, 1, 0, 1], len(b))
    ok = rng.random(sim.shape) > 0.3
    ok[0] = False
    for mask in (None, ok):
        v = blind.rank_probability(sim, r, mask)
        j = np.broadcast_to(r, sim.shape) if mask is None else r * mask
        expected = prior.auc(sim, y, j)
        np.testing.assert_allclose(
            np.where(v < 0, np.nan, np.where(y > 0, v, 1 - v)), expected, equal_nan=True
        )
    assert v[0] == -1
    # Equal scores cannot benefit from the order in which the gallery was stored.
    np.testing.assert_array_equal(
        blind.rank_probability(sim * 0, r), np.full(len(a), 0.5)
    )


def test_direction_only_is_chance_with_full_gallery():
    q = np.repeat([-1, -1, 1, 1], [400, 50, 50, 400])
    y = np.repeat([-1, 1, -1, 1], [400, 50, 50, 400])
    b = np.repeat([-1, 1], [10, 12])
    ref = np.array([-1] * 9 + [1] + [-1] + [1] * 11)
    sim = blind.all_cosine(q[:, None], prior.unit(b[:, None]))
    for mask in (None, q[:, None] == b[None]):
        p = blind.rank_probability(sim, ref, mask)
        hit = np.where(y > 0, p, 1 - p)
        r = heldout.paired(
            dict(content=hit, chance=np.full(len(y), 0.5)),
            prior.cells(q, y),
            np.arange(len(y)) % 25,
        )
        assert np.isclose(r["rates"]["content"], 0.5)
        assert heldout.guarded_verdict(r, []) != "incremental"


def test_same_fields_opposite_extrema():
    q = np.full((1, 512, 4), 100.0)
    q[:, 20, 1] = 150
    q[:, 258, 2] = 70
    q[:, -1] = [100, 104, 99, 103]
    p = q.copy()
    p[:, 1:-1] = q[:, 1:-1][:, ::-1]
    assert prior.order(q[:, :, 1:3])[0] == -1 and prior.order(p[:, :, 1:3])[0] == 1
    for k, x in blind.unordered(q).items():
        np.testing.assert_array_equal(x, blind.unordered(p)[k])


def test_overlaps_excluded_and_no_held_label_effect():
    clock = np.array([[0, 9, 1], [4, 11, 1], [10, 19, 2], [19, 23, 3], [32, 42, 3]])
    _, keep, val = list(blind.folds(clock))[1]
    assert keep.tolist() == [True, False, False, False, True]
    assert val.tolist() == [False, False, True, False, False]
    rng = np.random.default_rng(1)
    n = 64
    t = np.arange(n)
    clock = np.stack([t * 100, t * 100 + 99, t // 16], 1)
    x = rng.normal(size=(n, 96))
    y = np.resize([-1, 1, -1, 1], n)
    r = np.resize([-1, -1, 1, 1], n)
    raw = rng.normal(size=(n, 2048))
    s, info, p = blind.fit(x, y, r, raw, clock)
    y[:16] *= -1
    raw[:16] += rng.normal(size=(16, 2048))
    u, _, a = blind.fit(x, y, r, raw, clock)
    np.testing.assert_allclose(a[:16], p[:16], atol=1e-12)
    assert not np.allclose(s, u)
    assert len(info["folds"]) == 4


def test_df_bound_under_collinearity_and_wide_noise():
    rng = np.random.default_rng(784)
    for d in (4, 512):
        x = rng.normal(size=(80, d))
        x[:, 1] = x[:, 0]
        y = rng.normal(size=(len(x), 2))
        w = np.linspace(0.1, 3, len(x))
        a, b, meta = blind.solutions(x, y, w)
        np.testing.assert_allclose(a, prior.ridge(x, y, w)[0], rtol=1e-8, atol=1e-9)
        assert meta["bounded_df"] <= meta["bound"] + 1e-7
        assert meta["lambda_bounded"] >= meta["lambda_base"]
        assert np.linalg.norm(b[:-1]) <= np.linalg.norm(a[:-1]) + 1e-9
        if d == 512:
            assert meta["original_df"] > 70
            assert meta["bounded_df"] < 9


def test_no_rescue_by_second_arm_or_original_selected_subset():
    def outcome():
        return {
            "external": {
                "robust": {
                    i: dict(status="incremental", oof_above_chance=True)
                    for i in ["original", "bounded", "full", "cross"]
                }
            }
        }

    results = {k: outcome() for k in ("873-A", "873-B", "874-A")}
    assert heldout.robust_consensus(results)["geometry"] == "incremental"
    a = results["874-A"]["external"]["robust"]
    a["full"]["status"] = "signal_only"
    a["bounded"]["oof_above_chance"] = False
    assert heldout.robust_consensus(results)["geometry"] == "not_established"
    assert heldout.robust_consensus(results)["independent"] == "calibration_unstable"
