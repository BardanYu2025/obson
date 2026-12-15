import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src import single as sr
from src.common import DESIGN, save_json
from src.inference import decode, encode
from src.model import Network
from src.loss import price_pair, windows
from .synthetic import Toy


def test_root_is_a_standalone_bottleneck():
    torch.set_num_threads(2)
    torch.manual_seed(37)
    net = Network("event").eval()
    m = Toy()
    cpu = torch.device("cpu")
    rows = [(1, 0), (3, 0)]
    z = encode(net.encoder, m, rows, cpu)
    root = encode(net.encoder, m, rows, cpu, scale=512)
    np.testing.assert_array_equal(root, z[:, -1])
    lone = decode(net.decoder, root, [50.0, 100.0], cpu)
    np.testing.assert_allclose(decode(net.decoder, root, [100.0, 200.0], cpu), 2 * lone)
    assert lone.shape == (2, 512, 4)
    damaged = torch.tensor(z).float()
    damaged[:, :-1] = float("nan")
    torch.testing.assert_close(
        net.decoder(damaged, root_only=True)[0],
        net.decoder(torch.tensor(root).float(), root_only=True)[0],
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError):
        decode(net.decoder, root[:, None], [1, 2], cpu)
    x, _ = windows(m, rows, cpu)
    u = torch.tensor(np.vstack([z, z])).float().requires_grad_()
    a, b = price_pair(net.decoder, u, x)
    ga = torch.autograd.grad(a, u)[0]
    gb = torch.autograd.grad(b, u)[0]
    assert torch.isfinite(ga).all() and torch.isfinite(gb).all()
    assert ga[:, :-1].count_nonzero() == 0 and (ga[:, -1].norm(dim=-1) > 0).all()
    assert (gb.norm(dim=-1) > 0).all()


def paths():
    return Toy().bars["value"][:, :512, :4]


def test_perfect_recovery_and_same_endpoint_wrong_order():
    x = paths()
    c = sr.closes(x)
    bad = c.copy()
    bad[:, :-1] += sr.bridge(c)[:, -2::-1] - sr.bridge(c)[:, :-1]
    line = c[:, -1:] * (np.arange(1, 513) / 512)
    base = np.repeat((x[:, :1, 0] * np.exp(line / 1e4))[:, :, None], 4, axis=2)
    base[:, 0, 0] = x[:, 0, 0]
    report, err = sr.compare(
        x,
        dict(single=x, full=x, compact=base, wrong=base, full_wrong=base),
        dict(linear=bad, initial=line),
        np.arange(len(x)),
    )
    assert np.array_equal(c[:, -1], bad[:, -1])
    assert report["signals"]["single_path"] and not report["signals"]["linear_path"]
    assert err["linear"]["path"].min() > 0 and err["single"]["path"].max() == 0
    for cell in report["measurements"]["single"].values():
        assert cell["f1"] == 1 and cell["step"] == cell["eight"] == cell["four"] == 0
    assert not sr.paired_gain(np.ones(16), np.zeros(16), np.zeros(16))["clear"]


def test_bytes_and_probe():
    x = paths()
    code = sr.compact(x)
    price = sr.expand(code, x[:, 0, 0])
    assert code.shape == (len(x), 256) and code[0].nbytes == 512
    o, h, low, c = price.transpose(2, 0, 1)
    assert (h >= np.maximum(o, c)).all() and (low <= np.minimum(o, c)).all()
    np.testing.assert_allclose(o[:, 0], x[:, 0, 0])
    # A predictable synthetic coordinate must generalize, test rows cannot affect the fit.
    a = np.arange(40, dtype="f2")[:, None] * np.ones((1, 256), dtype="f2")
    y = a[:30, :1].astype("f8") * np.arange(512)
    out = sr.ridge_close(a[:30], a[30:], y)
    np.testing.assert_allclose(
        out, a[30:, :1].astype("f8") * np.arange(512), rtol=0.001
    )
    np.testing.assert_allclose(out[0], sr.ridge_close(a[:30], a[30:31], y)[0])


def test_single_end_to_end(tmp_path, monkeypatch):
    market = Toy()
    market.receipt = "fixture"
    monkeypatch.setattr(sr, "ROOT", tmp_path)
    monkeypatch.setitem(sr.CFG, "ridge_windows", 8)
    names = [f"{a}-{s}" for a in DESIGN["arms"] for s in DESIGN["seeds"]]
    x = paths()
    rows = np.array([[i, 0] for i in range(16)])
    donor = rows[::-1].copy()
    active = np.arange(16) != 15
    panel = dict(
        inside=active.tolist(),
        addresses=rows.tolist(),
        blocks=list(range(16)),
        donors=donor.tolist(),
    )
    save_json(
        tmp_path / "configs/panels.json",
        dict(catalog="fixture", development={str(k): panel for k in DESIGN["periods"]}),
    )
    alt = x[::-1].copy() * x[:, :1, :1] / x[::-1, :1, :1]
    alt[-1] = np.nan
    code = sr.compact(x)
    for name in names:
        d = tmp_path / name / "dev"
        d.mkdir(parents=True)
        np.savez(d / "initial-price.npz", addr=rows, root=code)
        np.savez(d / "train-vectors.npz", addr=rows, whole=code, initial_512=code)
        for k in DESIGN["periods"]:
            np.savez(
                d / f"prices-{k}.npz",
                addresses=rows,
                market_block=np.arange(16),
                whole_block=active,
                match=donor,
                true=x,
                single=x,
                prediction=x,
                shuffle=alt,
                single_wrong=alt,
                embedding=np.repeat(code[:, None], 32, 1),
            )
    files = sr.finish(tmp_path, market, rows, dict(runs=dict.fromkeys(names)))
    assert all((tmp_path / f).is_file() for f in files)
    result = json.loads((tmp_path / files[0]).read_text())
    assert all(r["single_path"] for r in result["one_minute"].values())
    assert result["runs"]["rank-42"]["5"]["windows"] == 15
    with np.load(tmp_path / files[1]) as data:
        assert data["event-43_linear"].shape == (15, 512)
    with pytest.raises(ValueError, match="Changed price panel"):
        sr.read_panel(Path(d), 1, market, dict(panel, addresses=donor))


def test_expected_locations_respect_band_side_and_endpoints():
    actual = np.zeros((1, 2, 512), bool)
    called = actual.copy()
    actual[0, 0, [1, 2, 64, 130]] = True
    actual[0, 1, 510] = True
    called[0, 0, [1, 4, 64, 70, 510]] = True
    called[0, 1, [130, 510]] = True
    hits, expected = sr.location(actual, called)
    assert hits[0] == 3
    assert expected[0] == pytest.approx(4 / 63 + 2 / 64 + 1 / 63)
    assert sr.location(actual, called, 64, 128)[1][0] == pytest.approx(2 / 64)


def test_end_to_end_price_archive_on_synthetic_inputs(tmp_path, monkeypatch):
    from src import evaluate

    torch.set_num_threads(2)
    market = Toy()
    market.receipt = "test"
    market.panel = lambda *args: [(2, 0), (3, 0)]
    rows = [[0, 0], [1, 0], [4, 0]]
    donor = [[2, 0], [3, 0], None]
    panel = dict(
        addresses=rows, donors=donor, blocks=[0, 0, 0], inside=[True, True, False]
    )
    save_json(
        tmp_path / "configs/panels.json",
        dict(catalog=market.receipt, development={"1": panel}),
    )
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    net = Network("rank").eval()
    device = torch.device("cpu")
    dest = tmp_path / "dev"
    evaluate.evaluate(market, net, device, dest)
    actual, root, prices, blocks, _ = sr.read_panel(dest, "1", market, panel)
    rec = decode(net.decoder, root, actual[:, 0, 0], device)
    assert rec.shape == (2, 512, 4)
    np.testing.assert_allclose(rec, prices["single"], rtol=1.0e-6, atol=1.0e-6)
    assert len(blocks) == 2 and (dest / "single-gallery-1.svg").is_file()
