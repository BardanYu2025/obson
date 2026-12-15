"""End-to-end CPU check using planted evidence. No historical model or price files."""

from types import SimpleNamespace
import hashlib
import numpy as np
import pytest
import torch
from src import same_window as sw
from src.common import DESIGN as D, save_json, sha
from src.panel import labels, coverage
from src.challenges import challenge, grade
from src.diagnostics import paired_summary
from src.package import unpack


def fixture(n, split):
    ids = np.arange(n)
    x = np.zeros((n, 64))
    for i in ids:
        periods = ([27, 36], [8, 20, 19, 16], [18, 8, 9, 28], [7, 13, 9, 16, 18])[i % 4]
        # Balance the direction independently of the number of switches.
        v = np.repeat((-1.0) ** np.arange(len(periods)), periods) * (
            1 if (i // 4) % 2 else -1
        )
        x[i, :63] = v * (1 + np.arange(63) / 640)
    last = np.exp(x * 0.01)
    start = np.column_stack([np.ones(n), last[:, :-1]])
    prices = np.stack(
        [start, np.maximum(start, last), np.minimum(start, last), last], axis=2
    )
    p = dict(
        ohlc=prices,
        addr=np.column_stack([ids + 10000 * split, ids * 512]),
        start=ids * 512 + split * 1000000,
        end=ids * 512 + split * 1000000 + 511,
        block=ids // 8,
        product=ids % 5,
        **labels(prices),
    )
    p.update({"64_" + q: b for q, b in challenge(prices).items()})
    for q in sw.QUESTIONS:
        p["512_" + q] = np.full(n, -1)
    return p


def test_independent_switches_and_neutral_gap():
    p = fixture(32, 0)
    n, t = sw.switches(p["ohlc"])
    np.testing.assert_array_equal(n, np.tile([1, 3, 3, 4], 8))
    assert np.array_equal(t.sum(1), n)
    assert np.array_equal(np.where(t[0])[0], [27])
    flat = np.ones((2, 64, 4))
    flat[0, [1, 9, 21], :] = [[1.01] * 4, [1.02] * 4, [0.99] * 4]
    count, marks = sw.switches(flat)
    assert count.tolist() == [1, -1] and np.where(marks[0])[0].tolist() == [21]
    with pytest.raises(ValueError):
        sw.switches(flat[:, 1:])


def test_train_only_continuous_fit_and_paired_error():
    rng = np.random.default_rng(111)
    a = rng.normal(size=(1024, 3))
    b = rng.normal(size=(80, 3))
    y = rng.integers(1, 7, 1024)
    pred = sw.count_fit(a, b, y)
    np.testing.assert_allclose(sw.count_fit(a, b[:8], y), pred[:8], atol=1e-12)
    np.testing.assert_allclose(sw.count_fit(a, b, y + 2), pred + 2)
    # Unequal block sizes. The estimate is per-window, not a mean of block means.
    u = sw.count_gain(
        np.zeros(80), np.arange(80), np.zeros(80), np.minimum(np.arange(80), 10)
    )
    assert u["gain"] == 39.5 and u["support"] and u["lower95"] > 0
    assert not sw.count_gain(pred, pred, pred, np.zeros(80))["support"]
    assert (
        sw.count_scores(np.ones(3), np.array([1, 3, 7]), np.full(3, 0.5))[
            "rounded_exact_given_binary_correct"
        ]
        is None
    )


def test_vectors_reject_corruption_and_ignore_strength(tmp_path):
    q = tmp_path / "panel.npz"
    ids = np.arange(6).reshape(3, 2)
    x = np.ones((3, 256), dtype="f2")

    def save():
        np.savez(q, addr=ids, vector=x, whole=x, initial_64=x, initial_512=x)

    save()
    with pytest.raises(ValueError):
        sw.load_vectors(q, ids[::-1])
    x[:, 192:] = 4
    save()
    assert np.all(sw.load_vectors(q, ids)["whole"] == 1)
    x[0, 2] = np.inf
    save()
    with pytest.raises(ValueError):
        sw.load_vectors(q, ids)


def make_panels():
    train = fixture(2400, 0)
    dev = fixture(128, 1)
    expected = {
        split: {
            "64_" + k: {
                "sha256": hashlib.sha256(
                    p["64_" + k].astype("<i8").tobytes()
                ).hexdigest()
            }
            for k in sw.QUESTIONS
        }
        for split, p in zip(sw.SPLITS, (train, dev))
    }
    return train, dev, expected


def test_same_window_end_to_end(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    work = tmp_path
    download = work / "download"
    download.mkdir()
    train, dev, expected = make_panels()
    panels = dict(train=train, development=dev)
    version = "test-seal"
    plan = dict(
        identity=dict(release=version, catalog="fixture"),
        steps=D["updates"],
        seeds=D["seeds"],
        arms=D["arms"],
    )
    save_json(work / "plan.json", plan)
    h = sha(work / "plan.json")
    save_json(work / "plan-receipt.json", dict(sha256=h))
    cov = {key: coverage(p) for key, p in panels.items()}
    save_json(
        work / "source.json",
        dict(release=version, catalog="fixture", coverage=cov, questions=expected),
    )
    root = work / "experiment"
    (root / "configs").mkdir(parents=True)
    save_json(root / "configs/qualified.json", dict(catalog_sha256="fixture"))
    save_json(root / "configs/challenges.json", expected)
    save_json(root / "configs/support.json", dict(counts=cov))
    save_json(root / "release.json", dict(synthetic=True))
    monkeypatch.setattr(sw, "ROOT", root)
    import src.package as pkg

    monkeypatch.setattr(pkg, "ROOT", root)
    monkeypatch.setattr(sw, "panel", lambda m, k: panels[k])
    raw = {}
    for split, p in panels.items():
        rng = np.random.default_rng(len(p["addr"]))
        initial = rng.normal(size=(len(p["addr"]), 256)).astype("f2")
        planted = initial.copy()
        planted[:, :192] = 0
        for j, q in enumerate(sw.QUESTIONS):
            planted[:, j] = p["64_" + q]
        planted[:, 3] = sw.switches(p["ohlc"])[0]
        raw[split] = dict(
            addr=p["addr"],
            vector=planted,
            whole=initial,
            initial_64=initial,
            initial_512=initial,
        )
    tt, dd = (raw[k] for k in sw.SPLITS)
    z = [m[field].astype("f4") for field in ("vector", "whole") for m in (tt, dd)]
    outcomes, summary = grade(train, dev, *z, train["ohlc"], dev["ohlc"], z[2:] * 2)
    # Reuse the original scorer's outputs for the source comparison. Stand-in
    # unrelated legacy results are intentionally identical across the four runs.
    y = dev["64_order"]
    for key in [
        "query",
        "bank",
        "label",
        "block",
        "training_indices",
        "search_ref",
        "initial_rank",
        "probe_ref",
        "probe_label",
        "probe_block",
        "probe_query",
        "probe_train",
        "repeat_label",
        "repeat_block",
        "repeat_query",
        "repeat_train",
        "probe",
        "repeat",
        "search",
    ]:
        outcomes[key] = dev["block"] if key.endswith("block") else y
    history = {
        "1": {
            "bands": {
                "65-256": dict(
                    status="scored",
                    turn_available=True,
                    metrics=dict(
                        price_mae_bp=1.0,
                        upper_mae_bp=1.0,
                        lower_mae_bp=1.0,
                        peak_recall=0.8,
                        valley_recall=0.8,
                    ),
                    price=True,
                    wicks=True,
                    turn=True,
                )
            }
        }
    }
    comparisons = {
        key: dict(support=True, gain=0.0, lower95=-0.1, lower975=-0.2)
        for key in (
            "probe",
            "probe_shifted",
            "shifted",
            "search",
            "initial",
            "reversed_evidence",
        )
    }
    transfer = dict(process=summary, comparisons=comparisons)
    names = []
    for arm in D["arms"]:
        for seed in D["seeds"]:
            name = f"{arm}-{seed}"
            names.append(name)
            folder = work / name
            dest = folder / "dev"
            dest.mkdir(parents=True)
            for split in sw.SPLITS:
                np.savez(dest / (split + "-vectors.npz"), **raw[split])
            np.savez(dest / "answers.npz", **outcomes)
            save_json(dest / "metrics.json", history)
            save_json(dest / "transfer.json", transfer)
            ident = dict(arm=arm, seed=seed, plan=h)
            archive = download / (name + ".tar.gz")
            archive.write_bytes(b"fixture")
            reports = {f.name: sha(f) for f in dest.iterdir()}
            shared = dict(exposure=D["expected_exposure_sha256"], identity=ident)
            save_json(
                folder / "complete.json",
                dict(**shared, archive=sha(archive), reports=reports),
            )
            save_json(
                folder / "latest.json", dict(**shared, step=D["updates"], sha256="fake")
            )
            for key in ("diagnostics.json", "steps.jsonl"):
                save_json(folder / key, {})
            members = {f"dev/{k}": dict(sha256=v) for k, v in reports.items()}
            for key in ("diagnostics.json", "steps.jsonl", "latest.json"):
                members["run/" + key] = dict(sha256=sha(folder / key))
            save_json(
                download / (name + ".tar.gz.json"),
                dict(
                    checkpoint="fake",
                    clean_restore=True,
                    sha256=sha(archive),
                    members=members,
                ),
            )

    def four(value):
        return {k: value for k in names}

    decision = paired_summary(
        four(history),
        four(transfer),
        four(outcomes),
        four(D["expected_exposure_sha256"]),
    )
    save_json(work / "decision.json", decision)
    digest = sha(work / "decision.json")
    from src import single

    # This fixture only implements the semantic panels. Separate test replays all price panels.
    monkeypatch.setattr(single, "finish", lambda *args: ())
    sw.finish(work, SimpleNamespace(receipt="fixture"), version)
    assert digest == sha(work / "decision.json")
    file = download / "development-review.tar.gz"
    out = work / "opened"
    unpack(file, sw.read(download / "development-review.tar.gz.json"), out)
    assert all((out / f).exists() for f in sw.FILES)
    assert not list(out.rglob("*-vectors.npz"))
    summary = sw.read(out / sw.FILES[0])
    for seed in ("42", "43"):
        r = summary["seeds"][seed]["recurrence"]
        assert (
            r["balanced_accuracy"]["event_suffix"] == 1
            and r["balanced_accuracy"]["event_whole"] < 0.8
        )
        assert r["count"]["event_suffix"]["mae"] < 0.05
        assert r["comparisons"]["event_whole_vs_event_suffix"]["mae_saved"]["gain"] < 0
    with np.load(out / sw.FILES[1]) as f:
        assert (f["recurrence_count"] == f["recurrence_centers"].sum(1)).all()
        assert np.array_equal(f["order_query"], outcomes["64_order_query"])
    (work / "event-43/dev/answers.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed report"):
        sw.digest_inputs(work, version, "fixture")


def test_switch_is_localized_not_inferred_from_count():
    truth = np.zeros((3, 63), bool)
    truth[:, 2] = True
    scores = np.zeros((3, 63))
    scores[:, 0] = 200
    scores[0, 2] = 1
    scores[1, 3] = 1
    hits, packed = sw.locate(scores, truth)
    np.testing.assert_allclose(hits, [1, 0, 1 / 62])
    assert np.unpackbits(packed, axis=1, count=62)[0, 1] == 1


def test_same_count_different_locations_and_linear_identity():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(1024, 6))
    t = rng.normal(size=(60, 6))
    marks = np.zeros((len(a), 63), bool)
    marks[np.arange(len(a)), np.where(a[:, 0] > 0, 22, 48)] = True
    pred = sw.count_fit(a, t, marks)
    np.testing.assert_allclose(pred.sum(1), sw.count_fit(a, t, marks.sum(1)), atol=1e-9)
    assert set(np.argmax(pred, axis=1)) == {22, 48}


def test_agreement_requires_both_seeds_and_matching_initial_rows(tmp_path):
    def result(a, b, support=True):
        return dict(
            q=dict(
                comparisons=dict(
                    test=dict(accuracy=dict(support=support, lower95=a, upper95=b))
                )
            )
        )

    def choose(x, y):
        return sw.direction(dict(a=x, b=y), "q", "test", "accuracy")

    pos = result(0.01, 0.07)
    neg = result(-0.1, -0.02)
    assert choose(pos, neg) == "未定" and choose(pos, result(0, 0.1)) == "未定"
    assert choose(pos, pos) == "前者高" and choose(neg, neg) == "后者高"
    assert choose(pos, result(0.01, 0.05, False)) == "不足"
    ps = [fixture(12, k) for k in range(2)]
    for i, arm in enumerate(("rank", "event")):
        folder = tmp_path / f"{arm}-42" / "dev"
        folder.mkdir(parents=True)
        np.savez(folder / "answers.npz", placeholder=[1])
        for split, part in zip(sw.SPLITS, ps):
            z = np.ones((12, 256), dtype="f2")
            np.savez(
                folder / (split + "-vectors.npz"),
                addr=part["addr"],
                vector=z,
                whole=z,
                initial_64=z,
                initial_512=z * (1 + i),
            )
    with pytest.raises(ValueError, match="initial"):
        sw.load_seed(tmp_path, 42, ps)
