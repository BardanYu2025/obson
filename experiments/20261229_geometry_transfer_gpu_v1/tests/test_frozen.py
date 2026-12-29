"""Exercise recorder, score firewall, recovery and both exports on artificial quotes."""

import tarfile
import io
import numpy as np
import torch
from torch import nn
import pytest

from src import cli, engine
from src.data import Windows
from src.identity import CFG, read, save, check
from src.model import Model, relative, restore_quote
from src.panels import Pairing, name
from src.switches import design, SPANS
from src.trace import observe
from src.inference import encode_batch, decode


def data(n, side):
    q = np.tile([98, 99, 97, 98], (8, 512, 1))
    j = 512 - n // 2
    q[:, [j - 1, j - 9, 511, 503], 1] = [
        [102, 108, 101, 105],
        [105, 110, 103, 108],
        [102, 108, 109, 111],
        [105, 110, 98 + 1, 103],
    ] * 2
    if side == -1:
        q = 200 - q[:, :, [0, 2, 1, 3]]
    q *= 10000
    ok, loc, flags = design(q, n, side)
    assert ok.all() and np.array_equal(flags["switch"], [1, 1, 0, 0] * 2)
    t = np.zeros((8 * 512, 5), dtype="i8")
    t[:, 0] = np.arange(len(t))
    t[:, 1:] = q.reshape(-1, 4)
    return t, loc


class Panel:
    def __init__(self):
        self.cells = {}
        chunks = []
        for n in SPANS:
            for side in (1, -1):
                t, loc = data(n, side)
                start = 4096 * len(chunks)
                t[:, 0] += start
                t[2048:, 0] += 40320
                chunks.append(t)
                self.cells[name(n, side)] = tuple(
                    Pairing(
                        n,
                        side,
                        start + np.arange(s, s + 4) * 512,
                        loc[s : s + 4],
                        np.array(list("abab")),
                        np.zeros(4),
                        np.ones(4),
                        np.ones((4, 7)),
                        dict(balanced=True, supported=True),
                    )
                    for s in (0, 4)
                )
        self.tape = np.concatenate(chunks)
        query = self.tape[: 24 * 512].copy()
        query[:, 0] = np.arange(len(query)) + int(
            np.datetime64("2023-02-01", "m").astype(int)
        )
        self.rows = {
            "write": [("ab"[i % 2], "m", i * 512) for i in range(48) if i % 8 < 4],
            "dev": [("ab"[i % 2], "m", len(self.tape) + i * 512) for i in range(24)],
        }
        self.tape = np.concatenate([self.tape, query])
        self.access = []

    def get(self, label):
        self.access.append(label)
        if label == "read":
            return Windows(
                np.asarray(list("ab") * 8),
                np.arange(16) + 40320,
                np.arange(16) + 40831,
                self.tape[:8192, 1:].reshape(16, 512, 4) / 1e4,
                np.ones(16),
            )
        rows = self.rows["write"][:4] if label == "witness" else self.rows[label]
        k = len(rows)
        pos = np.array([r[2] for r in rows])
        x = self.tape[pos[:, None] + np.arange(512), 1:] / 1e4
        i = self.tape[pos, 0]
        return Windows(np.array(list("ab") * (k // 2)), i, i + 511, x, np.ones(k))


def test_full_network_record_and_projection():
    torch.manual_seed(15)
    torch.set_num_threads(2)
    net = Model().eval().requires_grad_(False)
    assert sum(p.numel() for p in net.parameters()) == 43361380
    panel = Panel()
    pair = panel.cells["96H"][0]
    q = pair.inputs(panel.tape, np.array([0]))
    z, layers, err = observe(net, q, pair.loc[:1])
    assert err.max() < CFG["fp32_relative"]
    assert layers.shape == (1, 9, 7) and (layers[0, :2, 3] == 0).all()
    assert np.array_equal(encode_batch(net, q[:, 0]), z[0])
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in net.modules())
    assert decode(net, z[0]).shape == (4, 512, 4)
    from src.stream import capture
    from src.inference import matrices

    frozen, hidden = capture(net, q[:, 0])
    np.testing.assert_array_equal(frozen, z[0])
    assert not net.encoder[-1]._forward_hooks
    projected = net.joint.pack(hidden.reshape(-1, 512, 512), matrices(net))
    np.testing.assert_array_equal(projected.numpy(), frozen[:, 3:])


class Pack(nn.Module):
    def matrices(self):
        return ()

    def pack(self, h, mats):
        return torch.nn.functional.pad(h[:, :, :4].flatten(1), (0, 2045))


class Block(nn.Module):
    def forward(self, x):
        return x


class Identity(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(()), requires_grad=False)
        self.encoder = nn.ModuleList(Block() for _ in range(6))
        self.joint = Pack()

    def record(self, q, lens, mats):
        x, _, a, s = relative(q, lens)
        h = torch.nn.functional.pad(x, (0, 508))
        for layer in self.encoder:
            h = layer(h)
        return torch.cat(
            [lens.float()[:, None], a[:, None], s[:, None], self.joint.pack(h, mats)], 1
        )

    def recover(self, z, mats, width):
        return restore_quote(
            z[:, 3:2051].reshape(-1, 512, 4),
            torch.ones((len(z), 512), dtype=torch.bool),
            z[:, 1],
            z[:, 2],
        )


def test_metadata_and_other_candidates_have_no_vote():
    rng = np.random.default_rng(72)
    p = Panel()
    w = p.get("witness")
    z = rng.normal(size=(4, 4096)).astype("f4")
    refs = {
        "96H": dict(ref_joint=rng.normal(size=(2, 4093)), products=np.array(["a", "b"]))
    }

    def direct():
        return engine.scored_records(z, z, w.price, w.product, refs, refs)["96H_joint"]

    scores = direct()
    z[:, :3] += 30
    np.testing.assert_array_equal(direct(), scores)
    z[0, 4:] *= -1
    np.testing.assert_array_equal(direct()[1:], scores[1:])
    assert direct()[0] != scores[0]
    with pytest.raises(ValueError):
        engine.score(
            z, np.array(["a"] * 4), refs["96H"]["ref_joint"], refs["96H"]["products"]
        )


def test_supply_reference_is_disjoint():
    panel = Panel()
    source = panel.cells["192L"][0]
    ref = engine.raw_reference(panel.tape, source)
    grid = ref["raw_supply"].reshape(-1, 512, 4)
    assert not np.any(grid[np.arange(2)[:, None], source.loc[:2, [0, 2]]])
    assert (np.count_nonzero(grid, axis=(1, 2)) == 2).all()


def test_artificial_full_run_and_replay(tmp_path, monkeypatch):
    p = Panel()
    w = tmp_path / "work"
    w.mkdir()
    ident = dict(release="synthetic", commit="synthetic")
    cfg = tmp_path / "configs"
    cfg.mkdir()
    save(cfg / "design.json", dict(cells={}))
    save(tmp_path / "release.json", dict(files={}))
    save(tmp_path / "delivery-ticks.json", {})
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "setup", lambda: (torch.device("cpu"), ident))
    monkeypatch.setattr(cli, "inputs", lambda: None)
    monkeypatch.setattr(cli, "offline_ticks", lambda: {})
    monkeypatch.setattr(cli, "prepare", lambda *a: (p, p.cells, dict(cells={})))
    save(cfg / "gallery.json", cli.itinerary(p)[2])
    data = io.BytesIO()
    np.savez(
        data,
        ids=[r[2] for r in p.rows["dev"]],
        blocks=p.get("dev").blocks,
        ticks=np.ones(24),
        per=np.ones((24, 5)),
        mae=np.zeros((24, 3)),
    )
    p.access.clear()
    monkeypatch.setattr(
        cli, "contents", lambda *a: {"scores/native-1.npz": data.getvalue()}
    )
    monkeypatch.setattr(cli, "restore", lambda *a: (Identity(), Identity(), {}))
    monkeypatch.setattr(cli, "unchanged", lambda *a: None)
    monkeypatch.setattr(cli.torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(cli.torch.cuda, "max_memory_reserved", lambda *a: 1)
    with pytest.raises(ValueError, match="Preflight required"):
        cli.execute(w, "run")
    cli.execute(w, "preflight")
    assert set(p.access) == {"witness", "write", "read"}
    assert not (w / "score-seal.json").exists()
    opened = []
    old_book = cli.answer_book

    def guarded(*args):
        sealed = read(w / "score-seal.json")
        assert set(sealed["scores"]) == set(CFG["arms"]) and "controls" in sealed
        assert not (w / "geometry-labels.npz").exists()
        opened.append(True)
        return old_book(*args)

    def interrupted(*args):
        assert (w / "score-seal.json").exists() and not (
            w / "geometry-labels.npz"
        ).exists()
        raise InterruptedError("interrupted after sealing")

    monkeypatch.setattr(cli, "answer_book", interrupted)
    with pytest.raises(InterruptedError):
        cli.execute(w, "run")
    progress = read(w / "score-seal.json")
    monkeypatch.setattr(
        cli, "study", lambda *a, **kw: pytest.fail("repeated intervention")
    )
    monkeypatch.setattr(
        cli, "collect", lambda *a, **kw: pytest.fail("repeated retrieval")
    )
    monkeypatch.setattr(cli, "answer_book", guarded)
    old = cli.natural

    def audited(*args):
        seal = read(w / "score-seal.json")
        assert set(seal["scores"]) == set(CFG["arms"])
        return old(*args)

    monkeypatch.setattr(cli, "natural", audited)
    cli.execute(w, "run")
    assert progress == read(w / "score-seal.json")
    done = read(w / "complete.json")
    report = read(w / "result.json")
    assert done["legacy_decision"] == "no_joint_claim"
    assert not report["selectivity_replication"]
    assert opened == [True] and done["decision"] == "insufficient_instrument"
    for arm in CFG["arms"]:
        a = report["arms"][arm]
        assert a["price"]["joint"]["mean"] == 1
        assert len(a["direct"]["cells"]) == 9 and len(a["direct"]["contrasts"]) == 8
        assert a["direct"]["contrasts"]["initial"]["mean"] == 0
        assert not a["direct"]["passed"]
        for cell in a["cells"].values():
            assert cell["trace"]["selectivity"]["trained"]["mean"] == 0
    for label in ("review", "full"):
        spec = done[label]
        f = w / "download" / spec["name"]
        check(f, spec)
        with tarfile.open(f) as a:
            assert len(a.getnames()) == spec["members"]
            assert not any(k.endswith(".pt") for k in a.getnames())
            with np.load(
                io.BytesIO(a.extractfile("873-A/trace-96H.npz").read()),
                allow_pickle=False,
            ) as data:
                assert ("ref_joint" in data.files) == (label == "full")
    cli.execute(w, "run")
    assert done == read(w / "complete.json")
    ident["different"] = True
    with pytest.raises(ValueError, match="changed"):
        cli.execute(w, "run")
