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
        self.rows = {"dev": [("a",), ("b",)] * 12}
        self.access = []

    def get(self, label):
        self.access.append(label)
        k = 4 if label == "witness" else 24
        x = self.tape[: k * 512, 1:].reshape(k, 512, 4) / 1e4
        i = int(np.datetime64("2023-02-01", "m").astype(int)) + np.arange(k) * 512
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


def test_metadata_and_other_candidates_have_no_vote(monkeypatch):
    rng = np.random.default_rng(72)
    p = Panel()
    w = p.get("witness")
    z = rng.normal(size=(4, 4096)).astype("f4")
    refs = {
        "96H": dict(ref_joint=rng.normal(size=(2, 4093)), products=np.array(["a", "b"]))
    }
    monkeypatch.setattr(engine, "encode_batch", lambda n, x: z)

    def direct():
        return engine.natural_scores(None, None, w.price, w.product, refs, refs)[0][
            "96H_joint"
        ]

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
    monkeypatch.setattr(cli, "contents", lambda *a: None)
    monkeypatch.setattr(cli, "restore", lambda *a: (Identity(), Identity(), {}))
    monkeypatch.setattr(cli, "unchanged", lambda *a: None)
    monkeypatch.setattr(cli.torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(cli.torch.cuda, "max_memory_reserved", lambda *a: 1)
    with pytest.raises(ValueError, match="Preflight required"):
        cli.execute(w, "run")
    cli.execute(w, "preflight")
    assert set(p.access) == {"witness"}
    assert not (w / "score-seal.json").exists()
    old = cli.natural

    def audited(*args):
        seal = read(w / "score-seal.json")
        assert set(seal["scores"]) == set(CFG["arms"])
        return old(*args)

    monkeypatch.setattr(cli, "natural", audited)
    cli.execute(w, "run")
    done = read(w / "complete.json")
    report = read(w / "result.json")
    assert done["decision"] == "no_joint_claim"
    assert not report["selectivity_replication"]
    for arm in CFG["arms"]:
        a = report["arms"][arm]
        assert a["price"]["joint"]["mean"] == 1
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
