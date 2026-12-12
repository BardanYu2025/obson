"""Exercise the stopped run layout with synthetic states and a long-expired clock."""

import shutil
from types import SimpleNamespace

import pytest
import torch

from src import continuation as cont, runtime, matrix, package
from src.balance import balanced_weights, parameter_digest
from src.common import DESIGN, ROOT, save_json, sha
from test_autoencoder import tiny, fixture


def small_init(seed, device, arm, weights):
    torch.manual_seed(seed)
    model = tiny(arm, weights)
    model.initial_parameter_sha256 = parameter_digest(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), betas=(0.9, 0.95), weight_decay=0.05
    )
    return model, optimizer


@pytest.fixture
def stopped(tmp_path):
    source = tmp_path / "old"
    work = tmp_path / "resumed"
    owner = {"experiment": ROOT.name, "release": "new", "release_commit": "new-git"}
    env = {"catalog": "market", "torch": "test", "cuda": "test", "capability": [12, 0]}
    base = {
        **env,
        "release": cont.PARENT["release_sha256"],
        "release_commit": cont.PARENT["commit"],
    }
    save_json(
        source / "experiment-owner.json",
        {"experiment": cont.PARENT["experiment"], "release": base["release"]},
    )
    save_json(
        source / "wall-clock.json",
        {"start_unix": 0, "deadline_unix": 86400, "release": base["release"]},
    )
    save_json(source / "qualification.json", {})
    save_json(source / "cache/catalog.json", {})
    (source / "cache/bars.bin").write_bytes(b"cache")
    norms = [[3.0, 0.1, 1.0, 0.2]]
    weights = balanced_weights(norms)[0]
    save_json(
        source / "loss-balance.json",
        {"identity": base, "weights": weights, "measurements": [{"norms": norms[0]}]},
    )
    calibrated = {
        **base,
        "loss_balance_sha256": sha(source / "loss-balance.json"),
        "loss_weights": weights,
    }
    models = {s: small_init(s, "cpu", "local", weights) for s in (42, 43)}
    by_seed = {
        str(s): model.initial_parameter_sha256 for s, (model, _) in models.items()
    }
    save_json(
        source / "initialization-plan.json",
        {"identity": calibrated, "by_seed": by_seed},
    )
    paired = {**calibrated, "paired_initializations": by_seed}
    save_json(
        source / "preflight.json",
        {"identity": paired, "loss_weights": weights, "micro_pairs": 16},
    )
    save_json(
        source / "plan.json",
        {
            "identity": paired,
            "training_steps": 24576,
            "micro_pairs": 16,
            "deadline_unix": 86400,
            "clock_sha256": sha(source / "wall-clock.json"),
            "preflight_sha256": sha(source / "preflight.json"),
        },
    )
    parent = {
        **paired,
        "arm": "local",
        "training_steps": 24576,
        "plan_sha256": sha(source / "plan.json"),
    }
    save_json(
        source / "local/fit-control.json", {"identity": parent, "seen_window_fit": True}
    )
    for name in cont.METADATA:
        shutil.copyfile(source / name, source / "local" / name)
    exposure = cont.read(ROOT / "configs/exposure.json")
    for seed, step in ((42, 24576), (43, 12800)):
        folder = source / "local" / f"seed-{seed}"
        save_json(
            folder / "initialization.json",
            {
                "arm": "local",
                "seed": seed,
                "learned_parameter_sha256": by_seed[str(seed)],
            },
        )
        for name in ("gradients", "fit", "tasks", "traces"):
            (folder / name).mkdir()
        net, opt = models[seed]
        for p in net.parameters():
            p.grad = torch.full_like(p, 0.02)
        opt.step()
        for state in opt.state.values():
            state["step"].fill_(step)
        runtime.write_checkpoint(
            folder, net, opt, parent, seed, step, 16, exposure[str(step)]
        )
    (source / "local/seed-43/traces/from-0.jsonl").write_bytes(
        b'{"step":12800}\n{"step":13024}\n{"ste'
    )
    finished = source / "local/seed-42"
    checkpoint = cont.read(finished / "latest.json")["sha256"]
    (finished / "witness.pt").write_bytes(b"witness")
    save_json(finished / "development/metrics.json", {})
    save_json(
        finished / "development/complete.json",
        {
            "checkpoint": checkpoint,
            "scope": None,
            "outputs": {"metrics.json": sha(finished / "development/metrics.json")},
        },
    )
    archive = source / "local/download/seed-42.tar.gz"
    archive.parent.mkdir()
    archive.write_bytes(b"synthetic archive")
    save_json(
        archive.with_name(archive.name + ".json"),
        {"checkpoint": checkpoint, "clean_cuda_restore": True, "sha256": sha(archive)},
    )
    return source, work, owner, env, models


def test_expired_run_preserves_completed_seed_and_first_real_joint_update(
    stopped, monkeypatch
):
    source, work, owner, env, models = stopped
    before = {p: sha(p) for p in source.rglob("*") if p.is_file()}
    ident = cont.open_run(source, work, owner, env)
    assert cont.read(work / "continuation.json")["wall_deadline"] is None
    assert (
        work / "local/seed-43/traces/from-0.jsonl"
    ).read_bytes() == b'{"step":12800}\n'
    monkeypatch.setattr(runtime, "init", small_init)
    market = fixture()
    market.training = lambda step: [(0, 0), (0, 100)]
    device = torch.device("cpu")
    net, opt = models[43]
    runtime.update(net, opt, market, 12801, 16, device, target_steps=24576)
    original = runtime.update
    calls = []

    class FirstStepReached(Exception):
        pass

    def first_update(model, optimizer, m, step, micro, target_device, *args, **kwargs):
        calls.append(step)
        assert (step, micro, kwargs["target_steps"]) == (12801, 16, 24576)
        original(model, optimizer, m, step, micro, target_device, *args, **kwargs)
        torch.testing.assert_close(model.state_dict(), net.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(
            optimizer.state_dict(), opt.state_dict(), rtol=0, atol=0
        )
        raise FirstStepReached

    monkeypatch.setattr(runtime, "update", first_update)
    with pytest.raises(FirstStepReached):
        matrix.run_matrix(
            SimpleNamespace(action="run", confirm_if_qualified=True),
            market,
            work,
            ident,
            device,
            {"confirmable_periods": [1, 5]},
        )
    assert calls == [12801]
    assert all(sha(p) == digest for p, digest in before.items())
    assert cont.read(work / "local/seed-42/latest.json")["step"] == 24576


def test_restart_uses_new_committed_step_and_preserves_parent(stopped):
    source, work, owner, env, models = stopped
    ident = cont.open_run(source, work, owner, env)
    folder = work / "local/seed-43"
    model, opt = models[43]
    for state in opt.state.values():
        state["step"].fill_(13056)
    exposure = cont.read(ROOT / "configs/exposure.json")["13056"]
    runtime.write_checkpoint(folder, model, opt, ident, 43, 13056, 16, exposure)
    reopened = cont.open_run(source, work, owner, env)
    assert runtime.read_checkpoint(folder, reopened, 43)["step"] == 13056
    assert (source / "local/seed-43/step-12800.pt").is_file()
    (folder / "latest.json").unlink()
    with pytest.raises(FileNotFoundError):
        cont.open_run(source, work, owner, env)


@pytest.mark.parametrize(
    "invalid", ["hash", "fit", "step", "source", "lock", "instability"]
)
def test_bad_import_cannot_publish_or_start_from_zero(stopped, invalid):
    source, work, owner, env, _ = stopped
    folder = source / "local/seed-43"
    if invalid == "hash":
        (folder / "step-12800.pt").write_bytes(b"broken")
    elif invalid == "fit":
        path = source / "local/fit-control.json"
        save_json(path, {**cont.read(path), "seen_window_fit": False})
    elif invalid == "step":
        save_json(folder / "latest.json", {"step": 0})
    elif invalid == "source":
        env["catalog"] = "other"
    elif invalid == "instability":
        save_json(folder / "stability-stop.json", {})
    elif invalid == "lock":
        with cont.exclusive(source / "process.lock"), pytest.raises(BlockingIOError):
            cont.open_run(source, work, owner, env)
        assert not work.exists()
        return
    with pytest.raises(ValueError):
        cont.open_run(source, work, owner, env)
    assert not work.exists()


def test_complete_matrix_collects_original_and_continued_seeds_once(
    stopped, monkeypatch, tmp_path
):
    source, work, owner, env, models = stopped
    ident = cont.open_run(source, work, owner, env)
    folder = work / "local/seed-43"
    model, opt = models[43]
    for state in opt.state.values():
        state["step"].fill_(24576)
    exposure = cont.read(ROOT / "configs/exposure.json")["24576"]
    runtime.write_checkpoint(folder, model, opt, ident, 43, 24576, 16, exposure)
    digest = cont.read(folder / "latest.json")["sha256"]
    save_json(folder / "development/metrics.json", {})
    save_json(
        folder / "development/complete.json",
        {
            "outputs": {"metrics.json": sha(folder / "development/metrics.json")},
            "scope": None,
            "checkpoint": digest,
        },
    )
    archive = work / "local/download/seed-43.tar.gz"
    archive.write_bytes(b"synthetic second archive")
    save_json(
        archive.with_name(archive.name + ".json"),
        {"checkpoint": digest, "clean_cuda_restore": True, "sha256": sha(archive)},
    )
    evidence = tmp_path / "test-code"
    save_json(evidence / "release.json", {"synthetic": True})
    for module in (matrix, package):
        monkeypatch.setattr(module, "ROOT", evidence)
    monkeypatch.setattr(
        matrix, "train", lambda *a: pytest.fail("completed training repeated")
    )
    args = SimpleNamespace(action="run", confirm_if_qualified=True)
    for _ in range(2):
        matrix.run_matrix(
            args,
            None,
            work,
            ident,
            torch.device("cpu"),
            {"confirmable_periods": [1, 5]},
        )
        report = cont.read(work / "download/development-review.tar.gz.json")
        assert report["sha256"] == sha(work / "download/development-review.tar.gz")
        assert report["members"]["continuation.json"] == sha(work / "continuation.json")
        assert all(
            f"local/seed-{seed}.tar.gz.json" in report["members"] for seed in (42, 43)
        )
        assert not (work / "download/confirmation.json").exists()
