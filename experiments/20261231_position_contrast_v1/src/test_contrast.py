from pathlib import Path
import json
import tarfile
import numpy as np
import pytest
from audit import (
    BOOK,
    CODES,
    ARMS,
    read_all,
    address,
    bank,
    products,
    pair_scores,
    chart_accuracy,
    facts,
    measure,
    verdict,
)
from cache import shards, load, directory
from base import sha, norm


def sample():
    s = np.tile(BOOK, (3, 1))
    q = np.arange(512, 768)
    idx = dict(products=np.repeat(["a", "b", "a"], 256), blocks=np.arange(256) % 24)
    return s, q, idx


def test_signs_and_ties():
    x = np.array([[[1, 3, 1, 2], [2, 2, 0, 1], [1, 1, 1, 1]]])
    assert facts(x)[0] == 1 and facts(x[:, ::-1])[0] == -1
    x[0, 2, 1] = 3
    assert facts(x)[0] == 0
    np.testing.assert_array_equal(address(BOOK), np.arange(256))
    np.testing.assert_array_equal(CODES.T @ CODES, 256 * np.eye(28))


def test_projections_and_veto():
    s, q, idx = sample()
    plan, use = bank(s, q, idx)
    assert len(plan) == 1 and use.sum() == 238
    assert plan[0][0].min() == 256
    rng = np.random.default_rng(337)
    np.testing.assert_allclose(
        read_all(s @ rng.normal(size=(8, 16)) + 5, q, plan), 0, atol=1e-12
    )
    np.testing.assert_allclose(read_all(products(s), q, plan)[use], CODES[use])
    s[260, 1] = 0
    assert not bank(s, q, idx)[1].any()


def test_balanced_four_and_nuisance():
    s, q, idx = sample()
    plan, use = bank(s, q, idx)
    correct = pair_scores(CODES)
    rng = np.random.default_rng(95)
    nuisance = rng.normal(size=(256, 8))
    i, j = np.triu_indices(8, 1)
    add = nuisance[:, i] + nuisance[:, j] + 1
    for v, expected in (
        (products(s), 1.0),
        (s, 1 / 3),
        (s.sum(1, keepdims=True) ** 2, 1 / 3),
    ):
        out = read_all(v, q, plan)
        score, n = chart_accuracy(pair_scores(out + add), correct)
        np.testing.assert_allclose(score[use], expected)
        assert np.array_equal(use, n > 0)
    assert n.max() == 36


def test_mechanism():
    s, q, idx = sample()
    x = np.full((len(s), 8, 64, 4), 3)
    x[:, :, 0, 1] = np.where(s == 1, 4, 3)
    x[:, :, 0, 2] = np.where(s == 1, 3, 2)
    x[:, :, 1, 1] = np.where(s == 1, 3, 4)
    x[:, :, 1, 2] = np.where(s == 1, 2, 3)
    out = measure(
        x.reshape(len(x), 512, 4),
        q,
        idx,
        np.arange(len(q)) % 3 == 0,
        [(k, products(s)) for k in ARMS],
    )
    assert (
        verdict(out) == "insufficient"
        and len(out["panels"]["all"]["comparisons"]["effects"]) == 12
    )


def test_restore_and_reject_swap(tmp_path):
    p = tmp_path / "plan.json"
    p.write_text("{}")
    rng = np.random.default_rng(140)
    v = rng.normal(size=(10, 4093)).astype("f4")
    idx = dict(offsets=np.arange(10), eight=np.tile(np.arange(8), (2, 1)))
    (tmp_path / "873-A").mkdir()
    for path, sl in shards("873-A", 10, 8):
        target = tmp_path / path
        np.savez(target, v=v[sl], offsets=idx["offsets"][sl])
        data = dict(
            identity=dict(plan=sha(p), arm="873-A", stage=path.name),
            file=dict(bytes=target.stat().st_size, sha256=sha(target)),
        )
        target.with_suffix(".receipt.json").write_text(json.dumps(data))
    z = norm(v[8:].astype(float)) @ norm(v[:8].astype(float)).T
    assert np.array_equal(load(tmp_path, "873-A", idx, z), v)
    with pytest.raises(AssertionError):
        load(tmp_path, "873-A", idx, z[::-1])
    target.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        load(tmp_path, "873-A", idx, z)


def test_fallback_archive(tmp_path):
    import cache

    (tmp_path / "download").mkdir()
    path = tmp_path / "download/gallery-v2-full.tar.gz"
    f = tmp_path / "fixture"
    f.write_bytes(b"ok")
    with tarfile.open(path, "w:gz") as t:
        for k in cache.read(cache.ROOT / "configs/archive.json")["files"]:
            t.add(f, arcname=k)
        for rel, _ in shards("873-A"):
            for name in [rel, rel.with_suffix(".receipt.json")]:
                t.add(f, arcname="cache/" + str(name))
    Path(str(path) + ".json").write_text(
        json.dumps(dict(name=path.name, bytes=path.stat().st_size, sha256=sha(path)))
    )
    with directory(tmp_path, ["873-A"]) as staged:
        assert (staged / "873-A/part-000000.npz").read_bytes() == b"ok"
    assert not staged.exists()


def test_shift_and_permutation():
    from audit import instruments

    s, q, idx = sample()
    v = products(s)
    plan, use = bank(s, q, idx)
    np.testing.assert_allclose(
        read_all(v + 3, q, plan), read_all(v, q, plan), atol=1e-12
    )
    np.testing.assert_allclose(
        read_all(v[:, ::-1], q, plan), read_all(v, q, plan), atol=1e-12
    )
    bad = instruments(s, np.ones((len(s), 512, 4)), q)["displaced"]
    assert np.array_equal(bad[: q[0]], v[: q[0]])
    wrong, _ = chart_accuracy(pair_scores(read_all(bad, q, plan)), pair_scores(CODES))
    assert wrong[use].mean() < 0.5
