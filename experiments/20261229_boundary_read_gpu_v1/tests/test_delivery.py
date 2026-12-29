import io
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from src import batch, cli, export, verify
from src.delivery import package, unpack
from src.identity import CFG, read, save, stamp
from src.questions import Boards
from src.train import initial


def test_extract_whitelist_and_wrong_source(tmp_path, monkeypatch):
    p = tmp_path / "sample"
    p.write_bytes(b"test")
    save(tmp_path / "pub", verify.ORDER["publication"])
    ticket = package(
        tmp_path / "archive",
        {
            "code/publication.json": tmp_path / "pub",
            "plan.json": p,
            "legit": p,
            "skip": p,
        },
    )
    root = tmp_path / "subset"
    monkeypatch.setitem(verify.ORDER, "plan", stamp(p))
    selected = {"legit": (root / "approved", stamp(p))}
    verify.extract(tmp_path / "archive", ticket, selected)
    assert list(root.iterdir()) == [root / "approved"]
    (root / "approved").write_bytes(b"fake")
    with pytest.raises(ValueError):
        verify.extract(tmp_path / "archive", ticket, selected)
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as t:
        t.addfile(tarfile.TarInfo("../escaped"), io.BytesIO())
    with pytest.raises(ValueError):
        verify.extract(bad, {"members": 1}, {})
    assert not (tmp_path / "escaped").exists()


def test_weight_bindings():
    for arm in CFG["arms"]:
        items = verify.targets(arm)
        assert len(items) == 9
        assert "run/long/fixed/step-1.pt" in items
        assert "run/long/shuffled/step-384.pt" in items
        assert "run/long/trained/step-384.pt" in items
        assert "run/long/raw_trained/step-384.pt" in items
        assert all("short/" not in k for k in items)
        assert verify.ORDER["arms"][arm]["archive"]["members"] == 173


def test_compact_formal_resume_and_review(tmp_path, monkeypatch):
    # Exercise formal orchestration with narrow synthetic representations, two heads, seven
    # panels, eight inputs, both parents. No production input, weights, or CUDA.
    for module in [cli, export]:
        monkeypatch.setattr(module, "WORK", tmp_path)
    monkeypatch.setitem(CFG, "epochs", 2)
    monkeypatch.setitem(CFG, "curve", [1, 2])
    monkeypatch.setitem(CFG, "read_sizes", [12, 18, 24])
    monkeypatch.setitem(CFG, "bootstrap", 32)
    monkeypatch.setattr(cli, "free", lambda n: None)
    monkeypatch.setattr(cli, "writer", lambda *args: None)
    monkeypatch.setattr(cli, "features", lambda name, z, w, p, d: z.clone())
    monkeypatch.setattr(cli, "old_rows", lambda *args: None)
    monkeypatch.setattr(batch, "initial", lambda d, s: initial(12, s))
    g = np.random.default_rng(3)
    w = SimpleNamespace()
    d = SimpleNamespace(
        held=np.arange(36) % 2 == 0,
        product=np.arange(36) % 6,
        blocks=np.arange(36) // 2,
    )
    y = g.choice([-1, 1], (24, 3, 8, 8)).astype("i1")
    truth = g.choice([-1, 1], (36, 3, 8, 8)).astype("i1")
    x = torch.from_numpy(g.normal(size=(24, 12)).astype("f"))
    u = torch.from_numpy(g.normal(size=(36, 12)).astype("f"))
    jobs = {
        "full": np.arange(24),
        **{f"{s}-{n}": np.arange(n) for n in [12, 18] for s in range(3)},
    }
    bd = {k: Boards(y[ids]) for k, ids in jobs.items()}
    groups = {"held": d.held, "seen": ~d.held}
    for k in ("verified", "plan", "plan-receipt"):
        save(tmp_path / (k + ".json"), {})
    endpoint = g.normal(size=(24, 72))

    def run(arm):
        return cli.formal(
            arm,
            w,
            d,
            x,
            u,
            jobs,
            y,
            endpoint,
            bd,
            Boards(truth),
            groups,
            truth,
            "cpu",
            "plan",
        )

    results = {}
    for arm in CFG["arms"]:
        results[arm] = run(arm)
        path = tmp_path / "formal" / arm
        assert len(list(path.glob("*/*/done.json"))) == 56
        for p in path.glob("*/*/done.json"):
            who = export.verify_state(p.parent, "cpu")
            assert who["seed"] == int(arm[:3]) and who["job"] == p.parent.name
        assert not results[arm]["decision"]["seen"]["representation"]
        assert (
            len((path / "learning.csv").read_text().splitlines())
            == 1 + 8 * 7 * 2 * 2 * 4
        )
        if arm == CFG["arms"][0]:
            assert run(arm) == results[arm]
        results[arm]["export"] = {"ticket": {}}
    export.finish(results)
    receipt = read(tmp_path / "complete.json")["review"]
    folder = tmp_path / "empty"
    folder.mkdir()
    unpack(tmp_path / "download" / receipt["name"], receipt, folder)
    assert len(list(folder.rglob("rows.npz"))) == 16
    assert len(list(folder.rglob("scores.npz"))) == 2
    assert not list(folder.rglob("*.pt"))
    assert not read(folder / "summary.json")["promotion"]
