import json
from pathlib import Path
import pytest
import torch
from src.model import Arithmetic, Memory, dct, choose, objective, cells
from src.run import train, read_cells, matrix
from src.data import generate, window
from src.metrics import score, stability

cfg = json.loads((Path(__file__).parents[1] / "configs/design.json").read_text())
torch.set_num_threads(2)


@pytest.mark.parametrize("mode", ["plain", "split"])
def test_decode_only_from_packed(mode):
    torch.manual_seed(7)
    net = Memory(mode, 64).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.01)
        x = window(generate(1311, 20, 135, "variable"))
        for adaptive in [True, False]:
            z, y = read_cells(net, x, "adaptive" if adaptive else "fixed")
            assert z.shape == (135, 192)
            restored = Memory(mode, 64).eval()
            restored.load_state_dict(net.state_dict())
            y2 = restored.decode(z[3:4].clone(), adaptive)
            assert torch.allclose(y2, y[3:4], atol=5e-6)
            if mode == "split":
                assert torch.allclose(
                    cells(y)[:, 1:].sum(-1), cells(x)[:, 1:].sum(-1), atol=1e-5
                )
            idx = net.addresses(z[:, :128].reshape(-1, 64, 2), adaptive)
            assert (idx.diff(dim=1) > 0).all()
            flags = torch.zeros(len(z), 128).scatter_(1, idx, 1)
            assert (flags[:, 1::2] <= flags[:, ::2]).all()


def test_ties_time_and_no_extra_channel():
    ix = choose(torch.ones(5, 64, 2))
    assert torch.equal(ix, torch.arange(64)[None].expand_as(ix))
    net = Memory("split", 64)
    with pytest.raises(ValueError):
        net.decode(torch.zeros(32, 193), True)
    for n, k in [(8, 3), (511, 192)]:
        a = dct(n, k)
        assert torch.allclose(a @ a.T, torch.eye(k), atol=2e-6)


def test_input_scope():
    x = generate(888, 2, 16, "held")
    original = window(x)
    x[:, 512:] += 100
    assert torch.equal(original, window(x))
    for s in ["variable", "held", "iid"]:
        x = window(generate(1745, 5, 16, s))
        assert x.shape == (16, 511)
        assert torch.allclose(x.square().mean(1), torch.ones(16))
    for n in (512, 517, 520, 564):
        assert generate(17272, 99, 256, "held", n).shape == (256, n)
    with pytest.raises(ValueError):
        window(torch.zeros(1, 512))


def test_paired_and_controls():
    x = window(generate(7854, 1, 33, "iid"))
    for mode in ["plain", "split"]:
        net = Memory(mode, 64)
        v = net.decode(net.encode(x, False), False)
        ref = Arithmetic("cell")
        assert torch.allclose(ref.decode(ref.encode(x)), v, atol=2e-6)
        assert set(objective(net, x)) == set(cfg["loss_weights"])
    scores, g = score(x, x)
    assert scores["f1"] == 1 and scores["by_lag"]["16"]["f1"] == 1
    assert g[:, 0].sum() == scores["actual"] and g.shape == (len(x), 4)
    assert score(-x, x)[0]["f1"] == 0


def test_native_shift():
    a = generate(712, 5, 42, "iid")
    assert stability([window(a, k) for k in range(9)]) == 0
    assert stability([window(a, k) * (-1) ** k for k in range(9)]) > 0.4


def test_gradients_and_gate_isolated():
    c = Memory("split", 64)
    x = window(generate(811, 6, 8, "mix"))
    v = objective(c, x)
    v["gain"].backward()
    assert all(t.grad is None for t in c.encoder.parameters())
    assert all(t.grad is not None for t in c.gate.parameters())
    rows = [
        train(7121, mode, dict(cfg, steps=3, batch=8, stream=71585))[2]
        for mode in ("plain", "split")
    ]
    assert rows[0]["initial"] == rows[1]["initial"]
    assert rows[0]["exposure"] == rows[1]["exposure"]
    assert rows[0]["final"] != rows[1]["final"]


def test_dry_run_recover(tmp_path):
    tiny = dict(
        cfg,
        stream=82320,
        seeds=[121, 122],
        panels=dict(variable=91282),
        previous=811001,
        calibration=[82110, 48],
        steps=2,
        batch=6,
        n=24,
        slide=8,
        boot=30,
    )
    answer = matrix(tmp_path, tiny, False)
    stored = json.loads(json.dumps(answer, allow_nan=False))
    assert matrix(tmp_path, tiny, True) == stored
