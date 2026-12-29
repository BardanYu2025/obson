import numpy as np
import pytest
import json
import io
from types import SimpleNamespace
from .geometry import rank, BASES, NETWORKS
from .criteria import progress, board, factorial, build
from .tape import align, profiles
from .evaluate import score, summarize, MAIN
from .review import verify, stamp
from .identity import read, ROOT, CFG


def test_pause_and_speed():
    a = np.r_[0, 1, 2, 3, 4, 3, 2, 1, 0]
    b = np.r_[0, 4, 4, 4, 4, 4, 0, 0, 0]
    x = np.stack([a, b, -b]).astype(float)
    z, d, _ = progress(x)
    np.testing.assert_allclose(z[0], z[1])
    assert not np.allclose(d[0], d[1])
    np.testing.assert_allclose(z[0], -z[2])
    assert not np.any(progress(x * 0)[0])


def test_factorial_and_confound():
    patterns = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    table = board(np.tile(patterns, (2, 1)), np.tile([1, 0, 2, 2, 3, 1, 3, 0], (4, 1)))
    _, cols, _ = table
    left = patterns[:, 0, None] * patterns[None, :, 0]
    right = patterns[:, 1, None] * patterns[None, :, 1]

    def check(x):
        v = np.zeros((4, 8))
        np.put_along_axis(v, cols, x, axis=1)
        return factorial(v, table)

    assert not np.any(check(2 * left - right)[0])
    assert not np.any(check(left + right)[1])
    assert check(left * right)[1].mean() == 1.0
    assert check(-left * right)[1].mean() == 0.0
    assert not board(patterns, np.array([[0, 1, 2, 0, 1, 0, 0, 2]]))[0].any()


def test_join():
    x = np.arange(3, dtype=float)
    quote = np.ones((3, 4)) * 3
    src = np.column_stack([x, quote, x + 1, x, x])
    a = np.column_stack([x, quote * 1e4])
    assert align(src, a).shape == (3, 3)
    for j in (0, 2):
        wrong = a.copy()
        wrong[1, j] += 0.5
        with pytest.raises(ValueError):
            align(src, wrong)


def test_liquidity_units():
    vol = np.arange(1.0, 513.0)
    oi0 = np.arange(512.0) * 100
    a = np.column_stack([vol, oi0, oi0 + vol * 0.5])
    v, o, valid = profiles(np.stack([a, a * 7, a * 0]))
    np.testing.assert_allclose(o[:2], 0.5)
    np.testing.assert_allclose(v[0], v[1])
    np.testing.assert_array_equal(valid, [True, True, False])


def test_group_weights():
    g = np.repeat(np.arange(20), np.arange(10, 30))
    v = (g > 12).astype(float)
    z = summarize(g >= 0, g, g, dict(price=v), dict(non_ties=1), ["price"], {})
    assert z["support"] and z["scores"]["price"] == v.mean()
    assert not summarize(g < 3, g, g, {}, dict(non_ties=1), [], {})["support"]


def test_fixed_ranking_no_labels():
    n = 200
    rng = np.random.default_rng(7)
    log = rng.normal(size=(n + 8, 512, 4)).cumsum(1)
    log[:, :, 1] = log.max(2)
    log[:, :, 2] = log.min(2)
    time = np.tile(np.arange(512), (len(log), 1))
    ids = np.tile(np.arange(8), (n, 1))
    v = rng.random((n + 8, 16))
    args = log, time, ids, v, v, np.ones(len(v), bool)
    tests, design, extra, oracle = build(*args)
    other = build(log, time, ids, v[::-1], v[::-1], args[-1])
    for tag in extra:
        np.testing.assert_array_equal(extra[tag], other[2][tag])
    assert not np.array_equal(tests["volume"][0], other[0]["volume"][0])
    np.testing.assert_array_equal(rank(extra["clock"]), np.zeros((n, 28)))
    raw = {k: rng.random(ids.shape) for k in BASES}
    models = {arm: {f: raw["price"] for f in NETWORKS} for arm in CFG["arms"]}
    models["873-B"]["trained"] = rng.random(ids.shape)
    r = score(
        raw,
        (tests, design, extra, oracle),
        np.arange(n) % 24,
        np.arange(n) % 19,
        models,
    )
    assert all(not r["supporting_evidence"][k] for k in MAIN)
    assert r["volume"]["models"]["873-A"]["contrasts"]["initial"]["mean"] == 0


def test_binding():
    policy = read(ROOT / "configs/binding.json")
    cfg = {
        "contract": {"device": policy, "gallery": read(ROOT / "configs/gallery.json")}
    }
    data = {"plan.json": json.dumps(cfg).encode()}
    receipt = stamp(data["plan.json"])
    data["plan-receipt.json"] = json.dumps(receipt).encode()

    def pack(**kw):
        f = io.BytesIO()
        np.savez(f, **kw)
        return f.getvalue()

    raw = {k: np.zeros((1, 8)) for k in BASES}
    ids = np.arange(8)[None, :]
    group = np.zeros(1)
    data["controls.npz"] = pack(**raw, ids=ids, group=group)
    p = SimpleNamespace(
        rows={
            "write": [("p", "contract", i) for i in range(8)],
            "dev": [("q", "other", 10)],
        }
    )
    data["addresses.npz"] = pack(
        **{
            f"{name}_{field}": [r[j] for r in p.rows[key]]
            for name, key in [("gallery", "write"), ("query", "dev")]
            for j, field in enumerate(["product", "contract", "offset"])
        }
    )
    sig = dict(plan=receipt["sha256"], controls=stamp(data["controls.npz"]), scores={})
    report = {"arms": {}}
    for arm in CFG["arms"]:
        report["arms"][arm] = dict(
            price_replay=dict(
                max_abs_window_drift_bp=[0.0], mean_abs_coverage_drift=[0.0]
            )
        )
        buf = pack(row=[0], **{"sim_" + k: raw["price"] for k in NETWORKS})
        data[arm + "/all-scores.npz"] = buf
        sig["scores"][arm] = stamp(buf)
    data["result.json"] = json.dumps(report).encode()
    data["score-seal.json"] = json.dumps(sig).encode()
    assert len(verify(data, p, ids, group, raw)[1]) == 3
    data[arm + "/all-scores.npz"] += b"tamper"
    with pytest.raises(ValueError):
        verify(data, p, ids, group, raw)


def test_clock_alone_can_transfer():
    # A smooth time-of-day process can fake an apparent external success.
    n = 9
    time = np.arange(512)[None, :] + np.r_[np.arange(8) * 80, 160][:, None]
    pulse = (2 + np.sin(time * 2 * np.pi / 1440)).reshape(n, 16, 32).sum(-1)
    volume = np.sqrt(pulse / pulse.sum(1)[:, None])
    x = np.arange(512, dtype=float)[None, :, None] * np.ones((n, 1, 4))
    tests, _, scores, _ = build(
        x, time, np.arange(8)[None], volume, pulse, np.ones(n, bool)
    )
    assert scores["clock"].argmax() == 2
    assert (rank(scores["clock"]) * tests["volume"][0]).mean() > 0.4


def test_full_factorial_scores_and_arm_isolation():
    n = 720
    bits = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    states = np.tile(bits, (2 + n // 4, 1))
    ids = np.tile(np.arange(8), (n, 1))
    b = board(states, ids)
    rule = states.prod(1)
    perfect = rule[-n:, None] * rule[ids]
    raw = {k: np.zeros_like(perfect, dtype=float) for k in BASES}
    extra = {str(j): raw["price"] for j in range(6)}
    models = {arm: {f: raw["price"] for f in NETWORKS} for arm in CFG["arms"]}
    models["873-A"]["trained"] = models["873-B"]["trained"] = perfect.astype(float)
    result = score(
        raw,
        (
            {
                k: (rank(perfect), np.ones((n, 28), bool))
                for k in MAIN
                if k != "both_directions"
            },
            b,
            extra,
            perfect,
        ),
        np.arange(n) % 23,
        np.arange(n) % 19,
        models,
    )
    output = result["both_directions"]
    assert not output["two_A"] and output["models"]["873-A"]["passed"]
    assert output["scores"]["shortcut_product_of_moves"] == 1
