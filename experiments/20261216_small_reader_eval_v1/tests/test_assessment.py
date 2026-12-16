import json
import io
import hashlib
import tarfile
import numpy as np
import pytest
from src.panel import prepare, questions, digest, B, P
from src.score import accuracy, predict, resamples, summarize, progress
from src.run import evaluate, extract, validate


def fixture(split):
    n = 64 if split == "cal" else 27 * 4
    i = np.arange(n)
    prod = (i // 2) % 2
    sign = 2 * (i % 2) - 1
    task = np.stack([sign] * 3, axis=1)
    return dict(
        product=np.array(["aa", "bb"])[prod],
        idx=prod,
        block=(i // 4 - 20 if split == "cal" else i // 4),
        whole=(task, prod),
        address=(task, prod),
        offset=i,
        starts=i,
    )


def vectors(n, strong):
    v = np.zeros((n, 256), dtype="f2")
    v[:, 0] = 1
    if strong:
        v[1::2, 0] = -1
    return v


def test_truth():
    q = np.full((2, 512, 4), 100, dtype="i8")
    q[0, 0, 1] = 110
    q[0, 500, 2] = 90
    q[1, 10, 2] = 85
    q[1, 40, 1] = 115
    q[0, 100:, 3] = 101
    q[0, 100:, 1] = 102
    q[1, 1::2, 3] = 102
    q[1, 1::2, 1] = 102
    assert questions(q).tolist() == [[1, 1, -1], [-1, -1, 1]]


def test_balanced():
    y = np.array([-1, -1, 1, 0])
    valid = np.array([0.25, 0.25, 0.50, 0])
    boot = (np.ones((1, P["blocks"])), np.ones((1, 2)))
    m = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    for z in (m, np.zeros_like(m)):
        assert accuracy(z, y, np.zeros(4, int), valid, boot)[0] == 0.5
    assert accuracy(m * y[:, None], y, np.zeros(4, int), valid, boot)[0] == 1


def paired(monkeypatch):
    monkeypatch.setitem(P, "minimum_pairs", 8)
    a, b = fixture("cal"), fixture("dev")
    return a, b, prepare(a, b)[0]


def test_matched_and_label_free(monkeypatch):
    a, b, plan = paired(monkeypatch)
    y, blocks, w, draws = plan["whole"][0]
    for idx, q in draws:
        assert set(a["product"][idx].flatten()).isdisjoint(b["product"][q])
        assert set(a["block"][idx].flatten()).isdisjoint(b["block"][q])
    pred = predict(vectors(64, True), vectors(108, True), draws)
    assert (np.sign(pred) == y[:, None]).all()
    assert accuracy(pred, y, blocks, w, resamples())[:1] == (1.0,)
    a["block"][:] = 0
    with pytest.raises(ValueError):
        prepare(a, b)


def test_scope_and_seeds():
    def rec(score):
        x = np.array(score)
        return dict(
            macro=float(x.mean()), by_task=x.tolist(), ci95=[float(x.mean())] * 2
        ), np.full(21, x.mean())

    data = {
        (scope, k): dict(
            initial=rec([0.5] * 3), control=rec([0.5] * 3), example=rec([0.7] * 3)
        )
        for k in (42, 43)
        for scope in ("whole", "address")
    }
    assert summarize(data)["whole"]["example_increment"]
    data["whole", 43]["example"] = rec([0.5] * 3)
    assert not summarize(data)["whole"]["example_increment"]
    assert summarize(data)["near_transfer"]
    data["whole", 43]["example"] = rec([0.9, 0.5, 0.5])
    assert not summarize(data)["whole"]["example_increment"]
    for k in (42, 43):
        data["whole", k].update(control=rec([0.65] * 3), example=rec([0.65] * 3))
    s = summarize(data)
    assert s["whole"]["base_learning"] and not s["whole"]["example_increment"]
    assert not s["deployment_approved"] and not s["automatic_training"]


def test_trace():
    a = np.zeros((4096, 2, 12))
    a[:, :, 5] = (np.arange(len(a)) % 6)[:, None]
    for v in progress(a).values():
        np.testing.assert_array_equal(
            v["example_loss_by_length"], np.repeat(np.arange(6)[:, None], 2, axis=1)
        )
    with pytest.raises(ValueError):
        progress(a[:-1])


def test_from_review(tmp_path, monkeypatch):
    cal, dev, plan = paired(monkeypatch)
    files = {}

    def put(name, **kw):
        f = io.BytesIO()
        np.savez(f, **kw)
        files[name + ".npz"] = f.getvalue()

    def note(name, data):
        files[name + ".json"] = json.dumps(data).encode()

    def stamp(name):
        return dict(
            bytes=len(files[name]), sha256=hashlib.sha256(files[name]).hexdigest()
        )

    for k, f in [("calibration", cal), ("development", dev)]:
        put(k + "-1", **{s: f[s] for s in ("product", "block", "offset", "starts")})
    table = np.arange(4096 * 96).reshape(4096, 96)
    value = io.BytesIO()
    np.save(value, table)
    files["schedule.npy"] = value.getvalue()
    monkeypatch.setitem(B, "schedule", dict(schedule=digest(table)))
    initial = dict(initial="in")
    note(
        "plan",
        dict(
            source=B["parent"] | dict(release=B["parent"]["release_sha256"]),
            protocol=B["protocol"],
            exposure=B["schedule"],
            cache=B["cache"],
            preflight={"42": initial, "43": initial},
            coefficients={"42": 1, "43": 1},
        ),
    )
    note("plan-receipt", stamp("plan.json"))
    note("decision", dict(seeds={"42": {}, "43": {}}, holdout=False))
    logs = {}
    for seed in (42, 43):
        groups = {}
        for arm in P["arms"]:
            name = f"{seed}-{arm}"
            put(
                name,
                **{
                    f"{part}_{scope}": vectors(n, arm == "example")
                    for scope in ("address", "whole")
                    for part, n in [("cal", 64), ("dev", 108)]
                },
            )
            groups[arm] = {"detail": stamp(name + ".npz")["sha256"]}
        note(
            "score-" + str(seed),
            dict(
                seed=seed, initial="in", alpha=1, step=4096, verdict={}, groups=groups
            ),
        )
        put(f"train-{seed}", trace=np.zeros((4096, 2, 12)))
        note(
            f"seed-{seed}/latest",
            dict(
                seed=seed,
                initial="in",
                step=4096,
                plan=stamp("plan.json")["sha256"],
                exposure=digest(table),
                file="example.pt",
                sha256="ex",
                final=["a", "b"],
            ),
        )
        logs[str(seed)] = {
            "members": {
                "latest.json": stamp(f"seed-{seed}/latest.json"),
                "example.pt": {"sha256": "ex"},
                f"train-{seed}.npz": stamp(f"train-{seed}.npz"),
                f"score-{seed}.json": stamp(f"score-{seed}.json"),
            }
        }
    note("archives", logs)
    members = {k: stamp(k) for k in files}
    note("members", members)
    path = tmp_path / "test.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for k, v in files.items():
            desc = tarfile.TarInfo(k)
            desc.size = len(v)
            tar.addfile(desc, io.BytesIO(v))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            dict(
                name="readout-review.tar.gz",
                bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                members=members,
            )
        )
    )
    data, summary = extract(path, receipt)
    bank, _, _ = validate(data, summary, [cal, dev])
    result, _ = evaluate(bank, plan)
    assert result["decision"]["whole"]["example_increment"]
    json.dumps(result, allow_nan=False)
    data["schedule.npy"] = data["schedule.npy"][:-1] + b"z"
    with pytest.raises(ValueError):
        validate(data, summary, [cal, dev])
    with path.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        extract(path, receipt)
