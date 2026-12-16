"""Rehearse both seeds and interruption using generated bars and invented weights."""

import copy
import shutil

import numpy as np
import pytest
import torch
from src import cli, export
from src.data import as_inputs, digest
from src.diagnose import keys, paths, replay
from src.identity import CFG, ROOT, SOURCE, read, save, sha
from src.net import Memory, causal, prices
from src.parents import checked_archive, fingerprint, restore, verify_replay
from test_diagnosis import fixture


@torch.inference_mode()
def parent_witness(model, local, obs):
    # Mirror the original archive generation, independently of diagnostic
    # query_scores, rotate_keys, pool, forward and encode.
    assert model.summary.query.requires_grad and not torch.is_grad_enabled()
    h = model.record(local).half()
    s = model.summary
    close = obs[:, :, 3]
    ref = close[:, -1:]
    level = torch.asinh(close - ref if model.arm == "current" else close)
    seen = torch.ones_like(level)
    x = torch.cat(
        [
            causal(level[:, :, None], 9),
            h.float(),
            torch.asinh(ref / 8).expand_as(level)[:, :, None],
            seen[:, :, None],
        ],
        -1,
    )
    x = s.embedding(x)
    x = x + s.refine(x)
    a, b = s.keys(x).reshape(len(x), 512, 4, 2).unbind(3)
    key = torch.stack([a * s.cos - b * s.sin, a * s.sin + b * s.cos], -1).flatten(-2)
    weights = (
        (s.query @ key.transpose(1, 2) / 8**0.5)
        .masked_fill(~seen[:, None].bool(), -torch.inf)
        .softmax(-1)
    )
    mean = (x * seen[:, :, None]).sum(1) / seen.sum(1, keepdim=True)
    raw = torch.cat([mean[:, None], weights @ x], 1)
    return h, raw.half(), prices(model.record.inverse(h.float())), raw


def create_fake(folder, seed, quotes):
    tmp = folder / str(seed)
    tmp.mkdir(parents=True)
    nets = []
    output = []
    obs, local, _ = map(torch.from_numpy, as_inputs(quotes))
    for j, arm in enumerate(CFG["arms"]):
        torch.manual_seed(seed)
        initial = fingerprint(Memory(arm))
        torch.manual_seed(92913 + seed + j)
        m = Memory(arm).eval()
        output.extend(parent_witness(m, local, obs)[:3])
        nets.append(m)
    plan = dict(
        protocol=dict(arms=CFG["arms"]),
        source=dict(commit="synthetic", release="dummy"),
        preflight={str(k): {"initial": init_hash(k)} for k in CFG["seeds"]},
    )
    save(tmp / "plan.json", plan)
    table = np.zeros((4096, 96), dtype="i8")
    np.save(tmp / "schedule.npy", table)
    meta = dict(initial=initial, seed=seed, step=4096, plan=sha(tmp / "plan.json"))
    with (tmp / "step-4096.pt").open("wb") as f:
        torch.save(
            dict(**meta, arms=CFG["arms"], states=[m.state_dict() for m in nets]), f
        )
    with (tmp / "example.pt").open("wb") as f:
        torch.save(
            dict(seed=seed, step=4096, quotes=torch.tensor(quotes), output=output), f
        )
    note = dict(
        **meta,
        exposure=digest(table),
        file="step-4096.pt",
        sha256=sha(tmp / "step-4096.pt"),
        final=[fingerprint(m) for m in nets],
    )
    save(tmp / "latest.json", note)
    spec = export.archive(
        folder / f"fake-{seed}.tar.gz", {f.name: f for f in tmp.iterdir()}
    )
    return dict(**spec, latest=note)


def init_hash(seed):
    torch.manual_seed(seed)
    return fingerprint(Memory("first"))


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    bars, panels = fixture()
    folder = tmp_path / "inputs"
    specs = {
        str(s): create_fake(
            folder, s, bars["x"][: 4 * 513, :4].copy().reshape(4, 513, 4)
        )
        for s in (42, 43)
    }
    control = copy.deepcopy(SOURCE["panel"])
    for part in ("calibration", "development"):
        for key, q in panels[part].items():
            control[part][key]["addresses"] = digest(q["ix"])
    for k, v in dict(
        panel=control,
        source_release="dummy",
        source_commit="synthetic",
        archives=specs,
        plan=specs["42"]["latest"]["plan"],
    ).items():
        monkeypatch.setitem(SOURCE, k, v)
    return folder, bars, panels


def test_mismatches(synthetic, monkeypatch):
    folder, _, _ = synthetic
    models, logs = restore(folder, 42, torch.device("cpu"))
    for arm, pair in models.items():
        assert not any(p.requires_grad for m in pair for p in m.parameters())
        assert logs[arm]["U"]["elements"] == 2048
        assert logs[arm]["U"]["mismatches"] == 0
    meta = SOURCE["archives"]["42"]
    monkeypatch.setitem(meta["latest"], "seed", 43)
    with pytest.raises(ValueError, match="Wrong seed"):
        checked_archive(folder, 42)
    with (folder / meta["name"]).open("r+b") as f:
        f.write(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_archive(folder, 42)


def test_end_to_end(synthetic, tmp_path, monkeypatch):
    folder, bars, panels = synthetic
    work = tmp_path / "work"
    work.mkdir()
    # Stand-in sealed source for the isolated export subprocess. Never replace real files.
    root = tmp_path / "simulation"
    shutil.copytree(
        ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    save(root / "configs/binding.json", SOURCE)
    save(root / "configs/protocol.json", CFG)
    save(
        root / "release.json",
        dict(
            id=ROOT.name,
            schema="babel.experiment.release.v1",
            files={
                p.relative_to(root).as_posix(): sha(p)
                for p in root.rglob("*")
                if p.is_file()
            },
        ),
    )
    monkeypatch.setattr(export, "ROOT", root)
    stamp = {"release": sha(root / "release.json"), "commit": "fake"}
    monkeypatch.setattr(cli, "published", lambda: stamp)
    monkeypatch.setattr(
        cli, "device_setup", lambda: (torch.device("cpu"), {"gpu": "synthetic"})
    )
    monkeypatch.setattr(cli, "market", lambda *_: (folder, bars, panels))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_: 0)
    with pytest.raises(ValueError, match="Preflight required"):
        cli.run(work, folder, "run", stamp)
    cli.run(work, folder, "preflight", stamp)
    assert not (work / "records").exists()
    checks = read(work / "plan.json")["checks"]
    for seed in (42, 43):
        for arm in CFG["arms"]:
            witness = checks[f"{seed}_witness"][arm]
            assert set(witness) == {"v1_U", "U", "H", "OHLC"}
            assert all(witness[k]["mismatches"] == 0 for k in ["U", "H", "OHLC"])
    from src import diagnose

    original = diagnose.store

    def stop(*args):
        original(*args)
        raise InterruptedError("simulated")

    monkeypatch.setattr(diagnose, "store", stop)
    with pytest.raises(InterruptedError):
        cli.run(work, folder, "run", stamp)
    _, first, _ = paths(work, keys()[0])
    initial = first.stat().st_mtime_ns
    monkeypatch.setattr(diagnose, "store", original)
    cli.run(work, folder, "run", stamp)
    assert first.stat().st_mtime_ns == initial
    assert len(replay(work)["runs"]) == 16
    assert read(work / "decision.json")["updates"] == 0
    assert (work / "download/order-full.tar.gz").is_file()
    cli.run(work, folder, "run", stamp)
    with first.open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="SHA mismatch"):
        replay(work)


@pytest.mark.parametrize("arm", ["first", "current"])
@pytest.mark.parametrize("batch", [8, 128])
def test_frozen_matches_parent_before_rounding(arm, batch):
    torch.manual_seed(42)
    net = Memory(arm).eval()
    local, obs = torch.randn(2, batch, 512, 4)
    h, u, p, raw = parent_witness(net, local, obs)
    net.requires_grad_(False)
    with torch.inference_mode():
        ha, ua, _, raw_a, _ = net.encode(local, obs, capture=True)
        assert torch.equal(raw, raw_a)
        assert torch.equal(h, ha.half())
        assert torch.equal(u, ua.half())
        assert torch.equal(p, prices(net.record.inverse(ha)))


def test_legacy_does_not_rescue_bad_replay():
    u = torch.ones(8, 8, 32, dtype=torch.float16)
    h = torch.zeros(8, 512, 4, dtype=torch.float16)
    wrong = u.clone()
    for i in ((3, 7, 20), (5, 5, 6)):
        wrong[i] -= 2**-11
    original = [h, u, h.float()]
    invalid = [h, wrong, h.float()]
    log = verify_replay(42, "first", original, original, wrong)
    assert log["v1_U"] == dict(
        mismatches=2,
        elements=2048,
        max_abs=2**-11,
        first_indices=[[3, 7, 20], [5, 5, 6]],
    )
    with pytest.raises(AssertionError, match="seed=42 first U"):
        verify_replay(42, "first", invalid, original, u)
    wrong[0, 0, 0] = torch.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        verify_replay(42, "first", invalid, invalid, u)


def test_query_dispatch_under_inference():
    # CPU values can coincide across kernels. Also test the operation itself.
    from src.net import query_scores

    torch.manual_seed(67)
    q = torch.randn(7, 8, requires_grad=True)
    k = torch.randn(8, 512, 8)

    def trace(fn):
        with (
            torch.inference_mode(),
            torch.autograd.profiler.profile(record_shapes=True, use_kineto=False) as pf,
        ):
            out = fn()
        return out, [
            (e.name, e.input_shapes)
            for e in pf.function_events
            if e.name in ("aten::mm", "aten::bmm")
        ]

    want, parent = trace(lambda: q @ k.transpose(1, 2))
    _, previous = trace(lambda: q.detach() @ k.transpose(1, 2))
    actual, fixed = trace(lambda: query_scores(q.detach(), k))
    assert fixed == parent == [("aten::mm", [[4096, 8], [8, 7]])]
    assert previous == [("aten::bmm", [[8, 7, 8], [8, 8, 512]])]
    assert torch.equal(actual, want) and actual.stride() == want.stride()
